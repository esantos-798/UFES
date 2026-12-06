%% 
%% PASSO 3 (revisado, protocolo) - MQR padrao, ARX(1,nb,0), P0 = 1e4*I, passeio aleatorio q = 1e-6
% Alinhado ao script2 Python: P0 = 1e4 I; P- = P + Q (Q = q I); sem limite de traco.
% Fatores principais: lambda em {0.99, 0.98, 0.95}. lambda = 0.90 e VI recursiva ficam como exploratorio.
% Dados: dados_simulacao_Ts{20,100}ms.csv (semente 42, falha 10->9 Gbps em t = 150 s), como o Python.
% Centragem: medianas do protocolo (passo0). Indices alinhados ao RLS do Python (inicio em k = 2).

clear; clc; close all;
P0      = 1e4;
Q_RW    = 1e-6;
t_falha = 150;
LAMBDAS = [0.99 0.98 0.95];
config  = struct('ts', {20, 100}, 'ord', {[1 2 0], [1 1 0]}, 'nome', {'Ts20ms', 'Ts100ms'});

for c = 1:numel(config)
    ts_ms = config(c).ts;
    nb    = config(c).ord(2);
    nome  = config(c).nome;

    M = load(sprintf('modelo_protocolo_MATLAB_Ts%dms.mat', ts_ms));
    T = readtable(sprintf('dados_simulacao_Ts%dms.csv', ts_ms));
    t = T.tempo_s;
    u = T.trafego_u - M.um_m;
    y = T.atraso_y  - M.ym_m;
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

    fprintf('\n=== MQR padrao (%s, falha em t = %d s; semente 42) ===\n', nome, t_falha);
    i_pre  = find(t <= 145, 1, 'last');
    i_post = find(t >= 250, 1, 'first');
    fprintf('lambda |  a1 saudavel |  a1 falha |  b1 saudavel |  b1 falha\n');
    for il = 1:numel(LAMBDAS)
        fprintf('%6.2f | %12.4f | %9.4f | %12.4f | %9.4f\n', LAMBDAS(il), ...
            A1(il, i_pre), A1(il, i_post), B1(il, i_pre), B1(il, i_post));
    end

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
    saveas(fig, sprintf('fig_passo3_mqr_%s_revisado.png', nome));
end
fprintf('\n[OK] Passo 3 revisado concluido.\n');