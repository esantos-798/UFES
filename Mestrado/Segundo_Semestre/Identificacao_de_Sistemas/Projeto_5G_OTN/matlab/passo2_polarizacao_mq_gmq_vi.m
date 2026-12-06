%% PASSO 2 - Polarizacao do MQ, Estimadores Nao Polarizados (VI, MQE, GMQ) e Monte Carlo
% Equivalente a Questao 2 da Lista 2 (comparando MQ vs GMQ iterativo do gmq_iterativo.m,
% VI com instrumentos atrasados/modelados, EMQ/ARMAX, ACF/PACF dos residuos e histogramas).

clear; clc; close all;
if ~exist('dados_ident_5g_otn.mat', 'file')
    passo0_exportar_para_ident;
end
load('dados_ident_5g_otn.mat');

raiz = fileparts(pwd);
if ~exist(fullfile(raiz, 'monte_carlo_estimadores_Ts20ms.csv'), 'file')
    raiz = pwd;
end

cenarios = {
    'Ts20ms',  20,  ze_20ms,  15;
    'Ts100ms', 100, ze_100ms, 15;
};

for c = 1:size(cenarios, 1)
    nome_cen = cenarios{c, 1};
    ts_ms    = cenarios{c, 2};
    ze       = cenarios{c, 3};
    n_iter   = cenarios{c, 4};

    y = ze.y(:);
    u = ze.u(:);
    N = length(y);

    % --- 1. MQ Padrao para ARX(1,1,0): y(t) = -a1*y(t-1) + b1*u(t) + e(t)
    Psi = [-y(1:end-1), u(2:end)];
    Y   = y(2:end);
    th_mq = (Psi' * Psi) \ (Psi' * Y);
    res_mq = Y - Psi * th_mq;
    s2_mq = var(res_mq);
    cov_mq = s2_mq * inv(Psi' * Psi);
    ep_mq = sqrt(diag(cov_mq));

    % --- 2. Variavel Instrumental VI-1: instrumento z(t) = [-yhat_MQ(t-1), u(t)]
    yhat = Psi * th_mq;
    Z1   = [-yhat(1:end-1), u(3:end)];
    Psi2 = Psi(2:end, :);
    Y2   = Y(2:end);
    th_vi1 = (Z1' * Psi2) \ (Z1' * Y2);

    % --- 3. Variavel Instrumental VI-2: instrumento puramente de entrada z(t) = [u(t-1), u(t)]
    Z2 = [u(2:end-1), u(3:end)];
    th_vi2 = (Z2' * Psi2) \ (Z2' * Y2);

    % --- 4. MQE (EMQ / regressao pseudolinear com xi(t-1) como regressor do ruido)
    xi = res_mq;
    tht = [th_mq; 0];
    for it = 1:15
        X_mqe = [Psi2, xi(1:end-1)];
        tht = (X_mqe' * X_mqe) \ (X_mqe' * Y2);
        xi = [0; Y2 - X_mqe * tht];
    end
    th_mqe = tht(1:2);

    % --- 5. GMQ Iterativo (algoritmo do gmq_iterativo.m / Aguirre p. 296, nd = 1)
    th_gmq = th_mq;
    d1 = 0;
    for it = 1:n_iter
        xi_g = Y - Psi * th_gmq;
        % Estima filtro AR(1) D(q) = 1 + d1*q^-1 sobre xi_g
        d1 = -(xi_g(2:end)' * xi_g(1:end-1)) / (xi_g(1:end-1)' * xi_g(1:end-1));
        D_hat = [1, d1];
        yf = filter(D_hat, 1, y);
        uf = filter(D_hat, 1, u);
        Pf = [-yf(1:end-1), uf(2:end)];
        th_gmq = (Pf' * Pf) \ (Pf' * yf(2:end));
    end

    fprintf('\n=====================================================================\n');
    fprintf('PASSO 2 - ESTIMADORES EM %s (janela 0-60s, N=%d)\n', nome_cen, N);
    fprintf('=====================================================================\n');
    fprintf('Estimador |     a1     |     b1     | (a1 - a1_MQ)/ep_MQ\n');
    fprintf('MQ        | %10.4f | %10.4f | %+6.2f  (ep_MQ=%.4f)\n', th_mq(1),  th_mq(2),  0.0, ep_mq(1));
    fprintf('VI-1      | %10.4f | %10.4f | %+6.2f\n', th_vi1(1), th_vi1(2), (th_vi1(1)-th_mq(1))/ep_mq(1));
    fprintf('VI-2      | %10.4f | %10.4f | %+6.2f\n', th_vi2(1), th_vi2(2), (th_vi2(1)-th_mq(1))/ep_mq(1));
    fprintf('MQE       | %10.4f | %10.4f | %+6.2f\n', th_mqe(1), th_mqe(2), (th_mqe(1)-th_mq(1))/ep_mq(1));
    fprintf('GMQ (d1)  | %10.4f | %10.4f | %+6.2f  (d1=%.4f)\n', th_gmq(1), th_gmq(2), (th_gmq(1)-th_mq(1))/ep_mq(1), d1);

    % --- 6. ACF e PACF do residuo MQ (como no item 2.1 da Lista 2)
    fig1 = figure('Name', sprintf('Passo 2 - ACF e PACF %s', nome_cen), 'Position', [100 100 950 400]);
    subplot(1, 2, 1);
    autocorr(res_mq, 'NumLags', 20);
    title(sprintf('ACF do Residuo MQ (%s)', nome_cen));
    subplot(1, 2, 2);
    parcorr(res_mq, 'NumLags', 20);
    title(sprintf('PACF do Residuo MQ (%s)', nome_cen));
    saveas(fig1, sprintf('fig_passo2_acf_pacf_%s.png', nome_cen));

    % --- 7. Histograma do Monte Carlo (200 realizacoes ja geradas pelo script2b)
    mc_file = fullfile(raiz, sprintf('monte_carlo_estimadores_%s.csv', nome_cen));
    if exist(mc_file, 'file')
        T_mc = readtable(mc_file);
        fprintf('\n--- Monte Carlo (200 realizacoes) - %s ---\n', nome_cen);
        fprintf('Estimador | media(a1)  | dp_MC(a1)  | media(b1)  | dp_MC(b1)\n');
        cols_a = {'MQ_a1', 'VI_1_a1', 'VI_2_a1', 'MQE_a1', 'MQG_a1'};
        cols_b = {'MQ_b1', 'VI_1_b1', 'VI_2_b1', 'MQE_b1', 'MQG_b1'};
        nomes  = {'MQ', 'VI-1', 'VI-2', 'MQE', 'MQG/GMQ'};
        for k = 1:length(nomes)
            va = T_mc.(cols_a{k});
            vb = T_mc.(cols_b{k});
            fprintf('%-9s | %10.4f | %10.4f | %10.4f | %10.4f\n', ...
                nomes{k}, mean(va), std(va), mean(vb), std(vb));
        end

        fig2 = figure('Name', sprintf('Passo 2 - Histogramas MC %s', nome_cen), 'Position', [120 120 1000 450]);
        subplot(1, 2, 1);
        histogram(T_mc.MQ_a1, 20, 'FaceAlpha', 0.55); hold on;
        histogram(T_mc.VI_1_a1, 20, 'FaceAlpha', 0.55);
        histogram(T_mc.MQG_a1, 20, 'FaceAlpha', 0.55);
        xline(mean(T_mc.MQ_a1), 'b--', 'LineWidth', 1.5);
        xline(mean(T_mc.MQG_a1), 'r--', 'LineWidth', 1.5);
        xlabel('a_1'); ylabel('Frequencia');
        title(sprintf('Distribuicao de a_1 (200 realizacoes) - %s', nome_cen));
        legend({'MQ', 'VI-1', 'GMQ/MQG', 'Media MQ', 'Media GMQ'}, 'Location', 'best'); grid on;

        subplot(1, 2, 2);
        histogram(T_mc.MQ_b1, 20, 'FaceAlpha', 0.55); hold on;
        histogram(T_mc.VI_1_b1, 20, 'FaceAlpha', 0.55);
        histogram(T_mc.MQG_b1, 20, 'FaceAlpha', 0.55);
        xlabel('b_1'); ylabel('Frequencia');
        title(sprintf('Distribuicao de b_1 (200 realizacoes) - %s', nome_cen));
        legend({'MQ', 'VI-1', 'GMQ/MQG'}, 'Location', 'best'); grid on;
        saveas(fig2, sprintf('fig_passo2_histogramas_mc_%s.png', nome_cen));
    end
end
fprintf('\n[OK] Passo 2 concluido.\n');
