%% PASSO 3 - Estimadores Recursivos: MQR Padrao e MQR Instrumental
% Equivalente a Questao 3 da Lista 2 (adaptacao de MQRpadrao.m e MQRinstrumental.m),
% aplicado aos dados simulados com falha (queda de capacidade 10->9 Gbps em t = 150 s).
% Variamos o fator de esquecimento lambda em [0.90, 1.00].

clear; clc; close all;
if ~exist('dados_ident_5g_otn.mat', 'file')
    passo0_exportar_para_ident;
end
load('dados_ident_5g_otn.mat');

cenarios = {
    'Ts20ms',  t_sim_20ms,  u_sim_20ms,  y_sim_20ms,  u_media_20ms,  y_media_20ms;
    'Ts100ms', t_sim_100ms, u_sim_100ms, y_sim_100ms, u_media_100ms, y_media_100ms;
};

lambdas = [1.00, 0.99, 0.98, 0.95, 0.90];
t_falha = 150.0;

for c = 1:size(cenarios, 1)
    nome_cen = cenarios{c, 1};
    t   = cenarios{c, 2}(:);
    u   = cenarios{c, 3}(:) - cenarios{c, 5};
    y   = cenarios{c, 4}(:) - cenarios{c, 6};
    N   = length(t);

    % --- A) MQR Padrao (adaptado de MQRpadrao.m) com ARX(1,1,0): fi = [-y(k-1); u(k)]
    a1_mqr = zeros(length(lambdas), N);
    b1_mqr = zeros(length(lambdas), N);

    for il = 1:length(lambdas)
        lam = lambdas(il);
        P = 1000 * eye(2);
        teta = [0; 0];
        for k = 2:N
            fi = [-y(k-1); u(k)];
            erro = y(k) - teta' * fi;
            K_g  = (P * fi) / (lam + fi' * P * fi);
            teta = teta + K_g * erro;
            P    = (P - K_g * fi' * P) / lam;
            % Salvaguarda contra explosao de P quando excitacao cai
            if trace(P) > 1e6
                P = P * (1e6 / trace(P));
            end
            a1_mqr(il, k) = teta(1);
            b1_mqr(il, k) = teta(2);
        end
    end

    % --- B) MQR Instrumental (adaptado de MQRinstrumental.m): zeta = [u(k-1); u(k)]
    a1_vi = zeros(length(lambdas), N);
    b1_vi = zeros(length(lambdas), N);

    for il = 1:length(lambdas)
        lam = lambdas(il);
        P = 1000 * eye(2);
        teta = [0; 0];
        for k = 2:N
            fi   = [-y(k-1); u(k)];
            zeta = [u(k-1);  u(k)];
            erro = y(k) - teta' * fi;
            den  = lam + fi' * P * zeta;
            if abs(den) > 1e-9
                K_g  = (P * zeta) / den;
                teta = teta + K_g * erro;
                P    = (P - K_g * fi' * P) / lam;
                if trace(P) > 1e6
                    P = P * (1e6 / trace(P));
                end
            end
            a1_vi(il, k) = teta(1);
            b1_vi(il, k) = teta(2);
        end
    end

    fprintf('\n=== PASSO 3 - MQR RECURSIVO (%s, falha em t=%.0fs) ===\n', nome_cen, t_falha);
    idx_antes  = find(t <= 145, 1, 'last');
    idx_depois = find(t >= 250, 1, 'first');
    fprintf('lambda | a1_MQR (saudavel) | a1_MQR (falha) | b1_MQR (saudavel) | b1_MQR (falha)\n');
    for il = 1:length(lambdas)
        fprintf('%6.2f | %17.4f | %14.4f | %17.4f | %14.4f\n', ...
            lambdas(il), a1_mqr(il, idx_antes), a1_mqr(il, idx_depois), ...
            b1_mqr(il, idx_antes), b1_mqr(il, idx_depois));
    end

    fig = figure('Name', sprintf('Passo 3 - MQR Recursivo %s', nome_cen), 'Position', [100 100 1000 580]);
    leg_str = arrayfun(@(l) sprintf('\\lambda = %.2f', l), lambdas, 'UniformOutput', false);

    subplot(2, 1, 1);
    plot(t, a1_mqr', 'LineWidth', 1.1); hold on;
    xline(t_falha, 'k--', 'Falha (10->9 Gbps)', 'LineWidth', 1.3);
    title(sprintf('MQR Padrao: evolucao do polo a_1(t) (%s)', nome_cen));
    xlabel('Tempo (s)'); ylabel('a_1');
    legend(leg_str, 'Location', 'best'); grid on;

    subplot(2, 1, 2);
    plot(t, b1_mqr', 'LineWidth', 1.1); hold on;
    xline(t_falha, 'k--', 'Falha (10->9 Gbps)', 'LineWidth', 1.3);
    title(sprintf('MQR Padrao: evolucao do ganho b_1(t) (%s)', nome_cen));
    xlabel('Tempo (s)'); ylabel('b_1');
    legend(leg_str, 'Location', 'best'); grid on;
    saveas(fig, sprintf('fig_passo3_mqr_%s.png', nome_cen));

    fig_vi = figure('Name', sprintf('Passo 3 - MQR Instrumental %s', nome_cen), 'Position', [120 120 1000 450]);
    plot(t, a1_vi', 'LineWidth', 1.1); hold on;
    xline(t_falha, 'k--', 'Falha (10->9 Gbps)', 'LineWidth', 1.3);
    ylim([-1.5, 1.0]);
    title(sprintf('MQR Variavel Instrumental: evolucao de a_1(t) (%s)', nome_cen));
    xlabel('Tempo (s)'); ylabel('a_1 (VI)');
    legend(leg_str, 'Location', 'best'); grid on;
    saveas(fig_vi, sprintf('fig_passo3_mqr_vi_%s.png', nome_cen));
end
fprintf('\n[OK] Passo 3 concluido.\n');
