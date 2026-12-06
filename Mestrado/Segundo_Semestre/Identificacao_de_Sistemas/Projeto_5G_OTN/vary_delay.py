"""vary_delay.py -- varre os parametros que controlam o atraso na planta OMNeT++ Menor.

O atraso na planta e um RESULTADO (emergente da fila), nao uma entrada. Este script
varia os "botoes" que o controlam, roda a simulacao de verdade e agrega o atraso
medido por pacote, reutilizando o export_dataset.py do mesmo diretorio.

Botoes disponiveis (--knob):
    sr      taxa de servico do SR4 (Gbps)      -> controla o tempo de fila no WRR
    weight  peso WRR das filas URLLC (adimensional, eMBB=1) -> reparte o atraso
    token   generationInterval do token bucket URLLC (s) -> atraso de formacao
    load    productionInterval medio das fontes URLLC (s) -> carga ofertada

Uso (bash do Ubuntu WSL):
    python3 /mnt/c/UFES/Mestrado/Tese_de_Mestrado/paper-FGKCJ-2023/vary_delay.py \
        --knob sr --values 1.1,1.2,1.5 --seeds 3
    python3 .../vary_delay.py --knob weight --values 1,2,4,8 --seeds 5
    python3 .../vary_delay.py --knob token --values 0.0005,0.001,0.0015 --seeds 3
    python3 .../vary_delay.py --knob sr --values 1.1,1.5 --dry-run   # so gera o .ini
    # replicas LONGAS para a analise de Ts (ver script8_Ts_planta_pacotes.py):
    python3 .../vary_delay.py --knob sr --values 1.1,1.2 --seeds 5 --sim-time-limit 10s \
        --out ~/tese/paper-FGKCJ-2023/sweeps/sr_long

Saida (default ~/tese/paper-FGKCJ-2023/sweeps/<knob>/):
    packets.csv queue.csv runs.csv   (so desta varredura; o dataset principal fica intacto)
    summary.csv                      (p99 medio +/- IC95 por valor e classe)
    delay_vs_<knob>.png/.pdf         (curva de atraso vs parametro, banda = IC95)
"""

import argparse
import collections
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sem display: renderiza direto em arquivo
import matplotlib.pyplot as plt

# t de Student bicaudal 95% por numero de seeds (n-1 graus de liberdade)
T95 = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776,
       6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

COLOR = {"URLLC": "#c0392b", "eMBB": "#2471a3"}  # vermelho = URLLC, azul = eMBB

# Cada knob: como escrever a linha de .ini, rotulo do eixo x e avisos de estabilidade.
# A linha e montada por concatenacao (nao .format) porque os curingas {1,3} do OMNeT++
# colidiriam com as chaves de formatacao do Python.
KNOBS = {
    "sr": {
        "line": lambda v: "*.SR*.processingBitrate = " + str(v) + "Gbps",
        "xlabel": "taxa de servico do SR4 (Gbps)",
        "warn": lambda v: v < 1.06,  # abaixo disso rho > 1: fila cresce sem limite
        "warn_msg": "AVISO: SR < 1.06 Gbps => rho > 1, regime instavel (fila sem limite)",
    },
    "weight": {
        # gates 1,3,6,7 = filas URLLC (Q7,Q3,Q1,Q5); gates 0,2,4,5 = eMBB, peso 1
        "line": lambda v: '*.schR4.weights = "1 ' + str(int(v)) + " 1 " + str(int(v))
                          + ' 1 1 ' + str(int(v)) + " " + str(int(v)) + '"',
        "xlabel": "peso WRR para URLLC (eMBB = 1)",
        "warn": lambda v: False,
        "warn_msg": "",
    },
    "token": {
        "line": lambda v: "*.t{1,3}du*[*].generationInterval = " + str(v) + " s",
        "xlabel": "generationInterval do token bucket URLLC (s)",
        "warn": lambda v: v >= 0.002,  # token <= chegada media (500 pkt/s) => bucket saturado
        "warn_msg": "AVISO: generationInterval >= 0.002 s => token bucket saturado/perda",
    },
    "load": {
        "line": lambda v: "*.p{1,3}du*[*].productionInterval = exponential(" + str(v) + "s)",
        "xlabel": "productionInterval medio das fontes URLLC (s)",
        "warn": lambda v: v <= 0.001,  # chegada >= 1000 pkt/s contra 1000 token/s => perda
        "warn_msg": "AVISO: productionInterval <= 0.001 s => chegada >= taxa de tokens, ha perda",
    },
}


def p99(values):
    """Percentil 99 exato sobre a amostra de tempos, em segundos."""
    s = sorted(values)
    return s[min(len(s) - 1, int(0.99 * (len(s) - 1) + 0.5))]


def mean_ci(samples):
    """Media e meia-largura do IC95 (t de Student) de uma lista de p99 por seed."""
    n = len(samples)
    m = sum(samples) / n
    if n < 2:
        return m, 0.0, n
    var = sum((x - m) ** 2 for x in samples) / (n - 1)  # variancia amostral, s^2
    return m, T95.get(n, 1.96) * math.sqrt(var / n), n


def write_ini(sim_dir, knob, values, seeds, sim_time_limit=None):
    """Gera delay_sweep.ini que INCLUDE o omnetpp.ini original (nao o altera).

    Uma secao por valor do knob; cada secao roda `seeds` replicas via seed-set.
    O `interval` herdado de [Menor] (1..20) e fixado em 1 por *.np_vdu4 = 1, mas
    continua contando na numeracao: interval varia mais rapido que rep, logo os
    indices uteis sao 0, 20, 40, ... (interval=1 em todos).
    """
    sections = {}  # nome da secao -> valor do knob (para o agregado depois)
    lines = ["include omnetpp.ini", ""]  # puxa [General]/[Menor]/[Menor_leve] etc.
    for i, v in enumerate(values):
        name = "DelaySweep_%s_%d" % (knob, i)
        sections[name] = v
        lines += [
            "[%s]" % name,
            "extends = Menor_leve",       # perda zero, packetCapacity=50, recording ligado
            "*.np_vdu4 = 1",              # fixa o numero de UEs (interval=1)
            KNOBS[knob]["line"](v),       # o parametro varrido desta secao
        ]
        if sim_time_limit:                # duracao da simulacao (replicas longas)
            lines.append("sim-time-limit = " + sim_time_limit)
        lines += [
            "seed-set = ${rep=0..%d}" % (seeds - 1),  # uma replica por seed
            "",
        ]
    ini_path = sim_dir / "delay_sweep.ini"
    ini_path.write_text("\n".join(lines), encoding="utf-8")  # Python escreve ${} sem shell
    return ini_path, sections


def run_sections(sim_dir, ini_path, sections, seeds, outdir):
    """Roda cada secao no Cmdenv e devolve a lista de .sca gerados (com .vec par)."""
    binary = sim_dir.parent / "src" / "Artigo_SFI2"  # executavel compilado do projeto
    indices = ",".join(str(20 * r) for r in range(seeds))  # interval=1 fixo, rep=0..seeds-1
    log = open(outdir / "runs.log", "w", encoding="utf-8")
    for name in sections:
        cmd = [str(binary), "-u", "Cmdenv", "-c", name, "-r", indices, ini_path.name]
        print("rodando: %s -r %s" % (name, indices))
        r = subprocess.run(cmd, cwd=sim_dir, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            log.close()
            sys.exit("ERRO: simulacao falhou em %s (veja %s)" % (name, outdir / "runs.log"))
    log.close()
    scas = []
    for name in sections:
        for f in sorted((sim_dir / "results").glob(name + "-*#0.sca")):
            if f.with_suffix(".vec").exists():  # so runs com vetores interessam ao export
                scas.append(str(f))
    return scas


def export_and_aggregate(scas, sections, outdir, knob):
    """Chama o export_dataset.py so com os runs novos e agrega p99 +/- IC95."""
    exporter = Path(__file__).resolve().parent / "export_dataset.py"  # mesmo diretorio deste script
    subprocess.run([sys.executable, str(exporter), str(outdir)] + scas, check=True)

    # metadados por run: config -> valor do knob; (config, run) -> seed e p99 e2e por classe
    e2e = collections.defaultdict(dict)  # (value, cls) -> {run: p99_s}
    seeds_seen = collections.defaultdict(set)
    for r in csv.DictReader(open(outdir / "runs.csv", encoding="utf-8")):
        v = sections[r["config"]]
        e2e[(v, r["cls"])][r["run"]] = float(r["p99_delay_s"])  # p99 no sink CU, em s
        seeds_seen[(v, r["cls"])].add(r["seed"])

    # tempo de fila por run e classe -> uma amostra de p99 por seed
    qt = collections.defaultdict(list)  # (config, run, cls) -> [sojourn_s]
    for r in csv.DictReader(open(outdir / "queue.csv", encoding="utf-8")):
        qt[(r["config"], r["run"], r["cls"])].append(float(r["queueing_time_s"]))
    fila = collections.defaultdict(list)  # (value, cls) -> [p99 por seed]
    for r in csv.DictReader(open(outdir / "runs.csv", encoding="utf-8")):
        v = sections[r["config"]]
        vals = qt.get((r["config"], r["run"], r["cls"]))
        if vals:
            fila[(v, r["cls"])].append(p99(vals))

    # agregado final: media +/- IC95 sobre as replicas
    agg = {}  # (value, cls) -> (media_fila_s, ci_fila_s, media_e2e_s, n)
    for key, samples in fila.items():
        mf, cf, n = mean_ci(samples)
        me, _, _ = mean_ci(list(e2e[key].values()))
        agg[key] = (mf, cf, me, n)

    with open(outdir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["knob", "value", "cls", "n", "p99_fila_mean_s", "p99_fila_ci95_s",
                    "p99_e2e_mean_s"])
        for (v, cls), (mf, cf, me, n) in sorted(agg.items()):
            w.writerow([knob, v, cls, n, mf, cf, me])

    print("\n%-10s %-6s %-4s %-14s %-14s %-14s" %
          ("valor", "cls", "n", "p99_fila_us", "IC95_us", "p99_e2e_us"))
    for (v, cls), (mf, cf, me, n) in sorted(agg.items()):
        print("%-10s %-6s %-4d %-14.2f +/- %-10.2f %-14.2f" %
              (v, cls, n, mf * 1e6, cf * 1e6, me * 1e6))
    return agg


def plot_agg(agg, outdir, knob):
    """Curva de p99 vs valor do knob, com banda IC95, dois paineis (fila e e2e)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))  # polegadas
    fig.patch.set_facecolor("white")
    for ax, idx, ylabel, title in (
            (axes[0], 0, "p99 do tempo de fila no R4 (µs)", "(a) fila do WRR"),
            (axes[1], 2, "p99 do atraso fim-a-fim no CU (µs)", "(b) fim-a-fim")):
        ax.set_facecolor("white")
        for cls in ("URLLC", "eMBB"):
            pts = sorted((v, a[idx], a[1] if idx == 0 else 0.0)
                         for (v, c), a in agg.items() if c == cls)
            if not pts:
                continue
            xs = [p[0] for p in pts]                    # valor do knob no eixo x
            ys = [p[1] * 1e6 for p in pts]              # media do p99, em µs
            ci = [p[2] * 1e6 for p in pts]              # meia-largura do IC95, em µs
            ax.plot(xs, ys, color=COLOR[cls], marker="o", markersize=5,
                    linewidth=1.4, label=cls)
            ax.fill_between(xs, [y - c for y, c in zip(ys, ci)],
                            [y + c for y, c in zip(ys, ci)],
                            color=COLOR[cls], alpha=0.18, linewidth=0)
        ax.set_xlabel(KNOBS[knob]["xlabel"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Atraso vs. %s (banda = IC95 sobre seeds)" % knob, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / ("delay_vs_%s.%s" % (knob, ext)),
                    dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knob", required=True, choices=sorted(KNOBS),
                    help="parametro que varia o atraso")
    ap.add_argument("--values", required=True,
                    help="valores separados por virgula (unidade do knob)")
    ap.add_argument("--seeds", type=int, default=3, help="replicas por valor (default 3)")
    ap.add_argument("--sim-dir", type=Path,
                    default=Path.home() / "tese/paper-FGKCJ-2023/paper-FGKCJ-2023-OMNeT/simulations",
                    help="pasta simulations do projeto OMNeT++ (dentro do WSL)")
    ap.add_argument("--out", type=Path, default=None,
                    help="pasta de saida (default ~/tese/paper-FGKCJ-2023/sweeps/<knob>)")
    ap.add_argument("--sim-time-limit", default=None,
                    help="duracao de cada replica, ex.: 10s (se omitido, usa o do omnetpp.ini)")
    ap.add_argument("--dry-run", action="store_true",
                    help="so gera o .ini e imprime os comandos, sem rodar")
    args = ap.parse_args()

    values = [float(x) for x in args.values.split(",")]  # valores do knob na unidade dele
    for v in values:
        if KNOBS[args.knob]["warn"](v):
            print(KNOBS[args.knob]["warn_msg"], "(valor=%s)" % v)

    outdir = args.out or Path.home() / "tese/paper-FGKCJ-2023/sweeps" / args.knob
    outdir.mkdir(parents=True, exist_ok=True)
    ini_path, sections = write_ini(args.sim_dir, args.knob, values, args.seeds, args.sim_time_limit)
    print("ini gerado: %s" % ini_path)

    if args.dry_run:
        indices = ",".join(str(20 * r) for r in range(args.seeds))
        for name in sections:
            print("../src/Artigo_SFI2 -u Cmdenv -c %s -r %s delay_sweep.ini" % (name, indices))
        return

    scas = run_sections(args.sim_dir, ini_path, sections, args.seeds, outdir)
    print("%d runs exportados para %s" % (len(scas), outdir))
    agg = export_and_aggregate(scas, sections, outdir, args.knob)
    plot_agg(agg, outdir, args.knob)
    print("figura: %s" % (outdir / ("delay_vs_%s.png" % args.knob)))


if __name__ == "__main__":
    main()