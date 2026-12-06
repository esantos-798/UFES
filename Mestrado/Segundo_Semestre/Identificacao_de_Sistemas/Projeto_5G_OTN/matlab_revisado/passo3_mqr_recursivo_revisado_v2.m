%% PASSO 3 (revisado v2) - MQR padrao, ARX(1,nb,0), P0 = 1e4*I, passeio aleatorio q = 1e-6
% Alinhado ao script2 Python (versao atual):
%   - Centragem: medias de t <= 100 s (janela de estimacao T_EST) da propria serie de falha (semente 42).
%   - Resumo: "saudavel(val)" = media de 100 < t <= 150 s; "pos-falha" = media de t > 150 s.
%   - Inicio das recursoes em k = 2 (mesmo k0 do Python).
%   - P0 = 1e4 I; P- = P + q I (q = 1e-6); sem limite de traco.
% Fatores principais: lambda em {0.99, 0.98, 0.95}. lambda = 0.90 e VI recursiva: exploratorio.
% Dados: dados_simulacao_Ts{20,100}ms.csv (semente 42, falha 10->9 Gbps em t = 150 s), mesmos do Python.

clear; clc; close all;
P0      = 1e4;
Q_RW    = 1e-6;
T_EST   = 100;       % fim da janela de estimacao (centragem)
T_VAL   = 150;       % fim da janela de validacao (resumo "saudavel")
t_falha = 150;
LAMBDAS = [0.99 0.98 0.95];
config  = struct('ts', {20, 100}, 'ord', {[1 2 0], [1 1 0]}, 'nome', {'Ts20ms', 'Ts100ms'});

for c = 1:numel(config)
    ts_ms = config(c).ts;
    nb    = config(c).ord(2);
    nome  = config(c).nome;

    T     = readtable(sprintf('dados_simulacao_Ts%dms.csv', ts_ms));
    t     = T.tempo_s;
    u_raw = T.trafego_u;
    y_raw = T.atraso_y;

    % Centragem pela janela de estimacao (igual ao script2 Python)
    i_est = t <= T_EST;
    u_med = mean(u_raw(i_est));
    y_med = mean(y_raw(i_est));
    u = u_raw - u_med;
    y = y_raw - y_med;
    N = numel(t);
    nreg = 1 + nb;

    A1 = zeros(numel(LAMBDAS), N);
    B1 = A1;
    B2 = A1;
    for il = 1:numel(LAMBDAS)
        lam = LAMBDAS(il);
        P   = P0 * eye(nreg);
        th  = zeros(nreg, 1);
        for k = 2:N
            if nb == 1
                fi = [-y(k-1); u(k)];
            else
                fi = [-y(k-1); u(k); u(k-1)];
            end
            e  = y(k) - fi.' * th;
            Pf = P * fi;
            K  = Pf / (lam + fi.' * Pf);
            th = th + K * e;
            P  = (P - K * Pf.') / lam;
            P  = 0.5 * (P + P.') + Q_RW * eye(nreg);   % passeio aleatorio: P- = P + Q
            A1(il, k) = th(1);
            B1(il, k) = th(2);
            if nb == 2
                B2(il, k) = th(3);
            end
        end
    end

    % Resumo com as mesmas janelas do script2 Python
    i_val = (t > T_EST) & (t <= T_VAL);     % "saudavel(val)"
    i_pos = t > T_VAL;                      % "pos-falha"
    fprintf('\n=== MQR padrao (%s, semente 42) | centragem: u = %.3f Gbps, y = %.4f ms ===\n', ...
            nome, u_med, y_med);
    fprintf('lambda | saudavel(val): a1      b1     | pos-falha: a1      b1\n');
    for il = 1:numel(LAMBDAS)
        fprintf('%6.2f | %+12.4f %8.4f | %+12.4f %8.4f\n', LAMBDAS(il), ...
            mean(A1(il, i_val)), mean(B1(il, i_val)), ...
            mean(A1(il, i_pos)), mean(B1(il, i_pos)));
    end

    % Figura (mesmo formato de antes)
    fig = figure('Name', ['MQR ' nome], 'Position', [100 100 1000 580]);
    leg = arrayfun(@(l) sprintf('lambda = %.2f', l), LAMBDAS, 'UniformOutput', false);
    subplot(2, 1, 1);
    plot(t, A1.', 'LineWidth', 1.1); hold on;
    xline(t_falha, 'k--', 'Falha (10->9 Gbps)', 'LineWidth', 1.3);
    title(['MQR padrao: a_1(t) (' nome ')']); xlabel('Tempo (s)'); ylabel('a_1');
    legend(leg, 'Location', 'best'); grid on;
    subplot(2, 1, 2);
    plot(t, B1.', 'LineWidth', 1.1); hold on;
    xline(t_falha, 'k--', 'Falha (10->9 Gbps)', 'LineWidth', 1.3);
    title(['MQR padrao: b_1(t) (' nome ')']); xlabel('Tempo (s)'); ylabel('b_1');
    legend(leg, 'Location', 'best'); grid on;
    saveas(fig, sprintf('fig_passo3_mqr_%s_revisado_v2.png', nome));
end
fprintf('\n[OK] Passo 3 revisado v2 concluido.\n');
