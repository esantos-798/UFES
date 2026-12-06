%% PASSO 4 - Filtro de Kalman Linear (3 casos da Lista 2 Q6.1 + Calibrado + CUSUM)
% Equivalente a Questao 6.1 da Lista 2 (motorlinear.m / estimar_velocidade_motor_kalman.m),
% aplicado ao modelo ARX identificado da fila OTN nos dados com falha (t = 150 s).
%
% Compara:
%   Caso a: Q = 0.01 * s2, R = 0.01 * s2  (confia muito no modelo e na medida)
%   Caso b: Q = 0.01 * s2, R = 1.00 * s2  (confia muito no modelo e pouco na medida)
%   Caso c: Q = 1.00 * s2, R = 0.01 * s2  (confia pouco no modelo e muito na medida)
%   Caso d: Q = s2 (residuo ARX), R = (0.01 ms)^2 (ruido do sensor calibrado)

clear; clc; close all;
if ~exist('dados_ident_5g_otn.mat', 'file')
    passo0_exportar_para_ident;
end
load('dados_ident_5g_otn.mat');

% Usamos o cenario principal Ts = 20 ms com ARX(1,2,0) identificado em ze_20ms
m = arx(ze_20ms, [1 2 0]);
[A_poly, B_poly] = polydata(m);
sigma2 = m.NoiseVariance;
a1 = A_poly(2);          % y(t) = -a1*y(t-1) + b1*u(t) + b2*u(t-1)
b1 = B_poly(1);
b2 = B_poly(2);

% Modelo em espaco de estados (convencao da aula):
% x[k+1] = Ad * x[k] + (b1*u[k+1] + b2*u[k]) + T * w[k]
% y[k]   = Cd * x[k] + v[k]
Ad = -a1;
Cd = 1.0;
T_mat = 1.0;

t      = t_sim_20ms(:);
uc     = u_sim_20ms(:) - u_media_20ms;
ym     = y_sim_20ms(:) - y_media_20ms;        % saida medida (com ruido)
y_real = y_real_sim_20ms(:) - y_media_20ms;   % referencia deterministica da planta
N      = length(t);
t_falha = 150.0;

casos = {
    'Caso a: Q=0.01*s2, R=0.01*s2 (confia nos dois)',   0.01*sigma2, 0.01*sigma2;
    'Caso b: Q=0.01*s2, R=1.00*s2 (confia no modelo)',   0.01*sigma2, 1.00*sigma2;
    'Caso c: Q=1.00*s2, R=0.01*s2 (confia na medida)',   1.00*sigma2, 0.01*sigma2;
    'Caso d: Q=s2, R=(0.01ms)^2 (calibrado p/ deteccao)', sigma2,     0.01^2;
};

fprintf('\n=============================================================================\n');
fprintf('PASSO 4 - FILTRO DE KALMAN (Ts = 20 ms | ARX(1,2,0): a1=%.4f, b=[%.4f, %.4f])\n', ...
    a1, b1, b2);
fprintf('=============================================================================\n');
fprintf('%-48s | RMSE_saud | K_est | Cobert. 2sig\n', 'Caso');

idx_saud = (t >= 10.0) & (t < t_falha);

for c = 1:size(casos, 1)
    nome = casos{c, 1};
    Q = casos{c, 2};
    R = casos{c, 3};

    x_est = ym(1);
    P = R;

    y_est  = zeros(N, 1); y_est(1) = x_est;
    cov_y  = zeros(N, 1); cov_y(1) = P;
    ganho  = zeros(N, 1);
    inov   = zeros(N, 1);
    S_vec  = zeros(N, 1);
    cusum  = zeros(N, 1);
    kref   = 0.5;

    for k = 1:(N-1)
        % 1. Previsao (Time update)
        if k == 1
            ux = b1 * uc(k+1);
        else
            ux = b1 * uc(k+1) + b2 * uc(k);
        end
        x_pred = Ad * x_est + ux;
        P_pred = Ad * P * Ad' + T_mat * Q * T_mat';

        % 2. Correcao (Measurement update)
        nu = ym(k+1) - Cd * x_pred;
        S  = Cd * P_pred * Cd' + R;
        K  = (P_pred * Cd') / S;
        x_est = x_pred + K * nu;
        P     = (1 - K * Cd) * P_pred;

        y_est(k+1) = Cd * x_est;
        cov_y(k+1) = Cd * P * Cd';
        ganho(k+1) = K;
        inov(k+1)  = nu;
        S_vec(k+1) = S;

        % CUSUM unilateral sobre a inovacao padronizada
        z_k = nu / sqrt(S);
        cusum(k+1) = max(0, cusum(k) + z_k - kref);
    end

    err_med  = abs(y_est - ym);
    err_real = abs(y_est - y_real);
    rmse_s   = sqrt(mean((y_est(idx_saud) - y_real(idx_saud)).^2));
    cob_2sig = mean(err_real(idx_saud) <= 2*sqrt(cov_y(idx_saud))) * 100;

    fprintf('%-48s | %9.4f | %5.3f | %10.1f%%\n', nome, rmse_s, ganho(find(idx_saud,1,'last')), cob_2sig);

    % Grafico com os 4 paineis classicos da Lista 2 (Questao 6.1)
    fig = figure('Name', nome, 'Position', [100 100 1050 620]);
    sgtitle(nome);

    subplot(2, 2, 1);
    plot(t, cov_y, 'b', 'LineWidth', 1.2);
    title('Covariancia do erro de estimacao'); xlabel('Tempo (s)'); ylabel('Var(y) [ms^2]'); grid on;

    subplot(2, 2, 2);
    plot(t, ganho, 'r', 'LineWidth', 1.2);
    title('Ganho de Kalman K'); xlabel('Tempo (s)'); ylabel('Ganho K'); grid on;

    subplot(2, 2, 3);
    plot(t, err_med, 'g', 'LineWidth', 0.9); hold on;
    xline(t_falha, 'k--', 'LineWidth', 1.2);
    title('|y_{est} - y_{med}|'); xlabel('Tempo (s)'); ylabel('Erro [ms]'); grid on;

    subplot(2, 2, 4);
    plot(t, err_real, 'm', 'LineWidth', 0.9); hold on;
    xline(t_falha, 'k--', 'LineWidth', 1.2);
    title('|y_{est} - y_{real}|'); xlabel('Tempo (s)'); ylabel('Erro [ms]'); grid on;

    saveas(fig, sprintf('fig_passo4_kalman_caso_%d.png', c));

    if c == 4
        % Grafico adicional no estilo exemplo1c.m + CUSUM para deteccao de falhas
        fig_d = figure('Name', 'Kalman Calibrado + Deteccao CUSUM', 'Position', [120 120 1050 620]);
        subplot(2, 1, 1);
        sel = (t >= 135) & (t <= 175);
        plot(t(sel), y_real(sel) + y_media_20ms, 'b', 'LineWidth', 1.3); hold on;
        plot(t(sel), ym(sel) + y_media_20ms, 'g:', 'LineWidth', 0.9);
        plot(t(sel), y_est(sel) + y_media_20ms, 'r', 'LineWidth', 1.2);
        xline(t_falha, 'k--', 'Falha 10->9 Gbps', 'LineWidth', 1.3);
        legend({'y real', 'y medido', 'y filtrado (FK)'}, 'Location', 'best');
        title('Zoom em torno da falha (135-175 s): y real vs medido vs filtrado');
        xlabel('Tempo (s)'); ylabel('Atraso (ms)'); grid on;

        subplot(2, 1, 2);
        plot(t, cusum, 'r', 'LineWidth', 1.2); hold on;
        yline(220, 'k--', 'Limiar h = 220', 'LineWidth', 1.2);
        xline(t_falha, 'b--', 'Falha t = 150 s', 'LineWidth', 1.2);
        title('Detector CUSUM sobre a inovacao do Filtro de Kalman');
        xlabel('Tempo (s)'); ylabel('Estatistica g_k'); grid on;
        saveas(fig_d, 'fig_passo4_kalman_deteccao_cusum.png');
    end
end
fprintf('\n[OK] Passo 4 concluido.\n');
