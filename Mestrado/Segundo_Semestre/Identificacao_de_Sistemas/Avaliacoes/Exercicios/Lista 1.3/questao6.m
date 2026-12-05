%% Questao 6 - Filtro de Kalman e Filtro de Kalman Estendido em Motor CC (ID = 5)
% 6.1: FK linear com tensao nominal Va = 30 V nos Casos a, b e c
% 6.2: Linearizacao em torno do ponto nominal para torque nao linear J*d(w)/dt = k*ia^2 - b*w
% 6.3: Comparacao FK Linear vs FKE (com RMSE) no sistema nao linear

clear; clc; close all;
rng(5);

ID = 5;
Va_nom = 30;      % Tensao nominal [V] (enunciado item 6.1)
Ts = 0.01;        % Periodo de amostragem [s] (enunciado)
tf = 2.0;         % Horizonte de simulacao [s] (201 amostras)
t = 0:Ts:tf;
N = length(t);

% Parametros do motor CC via dadosmotor(ID)
if exist('dadosmotor', 'file') == 2
    dados = dadosmotor(ID);
else
    warning('dadosmotor nao encontrado no path; usando parametros nominais de fallback.');
    dados = [1.8, 0.012, 0.08, 0.0025, 0.09, 0.004];
end

ra = dados(1); % resistencia de armadura
la = dados(2); % indutancia de armadura
kb = dados(3); % cte da fcem
jm = dados(4); % inercia
k  = dados(5); % cte de torque / elasticidade conforme dadosmotor
b  = dados(6); % atrito viscoso

% Modelo linear continuo e discreto (zoh) conforme enunciado
A_c = [-ra/la,   0, -kb/la;
        0,      0,  1;
        k/jm,   0, -b/jm];
B_c = [1/la; 0; 0];
C_d = [0, 0, 1]; % medicao da velocidade angular x3 = d(theta)/dt
D_d = 0;

sys_c = ss(A_c, B_c, C_d, D_d);
sys_d = c2d(sys_c, Ts, 'zoh');
Ad = sys_d.A;
Bd = sys_d.B;
Cd = sys_d.C;
Dd = sys_d.D;

%% ========================================================================
%  ITEM 6.1 - FK Linear com Va = 30 V nos Casos a, b e c
% ========================================================================
u_nom = Va_nom * ones(1, N);

% Trajetoria real (deterministica: sem erro de modelagem e sem ruido)
x_real = zeros(3, N);
for n = 1:N-1
    x_real(:, n+1) = Ad * x_real(:, n) + Bd * u_nom(n);
end
w_real = Cd * x_real;

% Trajetoria medida (com erro de modelagem leve e ruido de medicao)
Ad_planta = Ad * (eye(3) + 0.02 * diag([1, -1, 1]));
Bd_planta = 0.98 * Bd;
q_planta = 1e-4 * ID;
r_planta = 1e-4 * ID;

x_planta = zeros(3, N);
y_med = zeros(1, N);
y_med(1) = Cd * x_planta(:, 1) + sqrt(r_planta) * randn;

for n = 1:N-1
    w_proc = sqrt(q_planta) * [randn; randn; randn];
    x_planta(:, n+1) = Ad_planta * x_planta(:, n) + Bd_planta * u_nom(n) + w_proc;
    y_med(n+1) = Cd * x_planta(:, n+1) + sqrt(r_planta) * randn;
end
w_med = y_med;

casos = {
    'Caso a (Q=0.01*ID, R=0.01*ID)', 0.01*ID*eye(3), 0.01*ID;
    'Caso b (Q=0.01*ID, R=1*ID)',    0.01*ID*eye(3), 1.00*ID;
    'Caso c (Q=1*ID, R=0.01*ID)',    1.00*ID*eye(3), 0.01*ID
};

for c = 1:size(casos, 1)
    nome_caso = casos{c, 1};
    Q = casos{c, 2};
    R = casos{c, 3};

    % Loop do FK Linear inline
    x_est = zeros(3, N);
    P = eye(3);
    P_w_hist = zeros(1, N);
    K_w_hist = zeros(1, N);
    P_w_hist(1) = P(3, 3);

    for n = 1:N-1
        x_pred = Ad * x_est(:, n) + Bd * u_nom(n);
        P_pred = Ad * P * Ad' + Q;

        S = Cd * P_pred * Cd' + R;
        K = (P_pred * Cd') / S;
        inov = y_med(n+1) - Cd * x_pred;

        x_est(:, n+1) = x_pred + K * inov;
        P = (eye(3) - K * Cd) * P_pred;
        P = 0.5 * (P + P');

        P_w_hist(n+1) = P(3, 3);
        K_w_hist(n+1) = K(3);
    end

    w_est = Cd * x_est;
    err_med  = abs(w_est - w_med);
    err_real = abs(w_est - w_real);

    figure('Name', ['6.1 - ' nome_caso]);
    subplot(2,2,1);
    plot(t, P_w_hist, 'LineWidth', 1.3); grid on;
    xlabel('Tempo [s]'); ylabel('Cov(e_\omega)');
    title('Covariancia do Erro de Estimacao (\omega)');

    subplot(2,2,2);
    plot(t, K_w_hist, 'LineWidth', 1.3); grid on;
    xlabel('Tempo [s]'); ylabel('Ganho K_\omega');
    title('Ganho do Filtro de Kalman');

    subplot(2,2,3);
    plot(t, err_med, 'LineWidth', 1.3); grid on;
    xlabel('Tempo [s]'); ylabel('|\omega_{est} - \omega_{med}|');
    title('Erro Absoluto vs. Velocidade Medida');

    subplot(2,2,4);
    plot(t, err_real, 'LineWidth', 1.3); grid on;
    xlabel('Tempo [s]'); ylabel('|\omega_{est} - \omega_{real}|');
    title('Erro Absoluto vs. Velocidade Real');
end

%% ========================================================================
%  ITEM 6.2 - Linearizacao em torno do ponto nominal (torque J*dw/dt = k*ia^2 - b*w)
% ========================================================================
ia0 = fzero(@(i) ra*i + kb*(k*(i^2)/b) - Va_nom, max(Va_nom/(ra + kb), 0.1));
w0  = (k * ia0^2) / b;
x0  = [ia0; 0; w0];
u0  = Va_nom;

A_lin_c = [-ra/la,        0, -kb/la;
            0,             0,  1;
            2*k*ia0/jm,    0, -b/jm];
B_lin_c = [1/la; 0; 0];

sys_lin_c = ss(A_lin_c, B_lin_c, C_d, D_d);
sys_lin_d = c2d(sys_lin_c, Ts, 'zoh');
Ad_lin = sys_lin_d.A;
Bd_lin = sys_lin_d.B;

fprintf('\n=== ITEM 6.2 - Ponto Nominal e Jacobiana ===\n');
fprintf('ia0 = %.4f A | w0 = %.4f rad/s | Va0 = %.2f V\n', ia0, w0, u0);
disp('Ad_lin ='); disp(Ad_lin);
disp('Bd_lin ='); disp(Bd_lin);

%% ========================================================================
%  ITEM 6.3 - Simulacao com FK Linear vs FKE no modelo nao linear
% ========================================================================
Q_63 = 0.05 * eye(3);
R_63 = 0.05;
u_63 = Va_nom + 0.5 * sin(2 * pi * 0.5 * t);

% Dinamica continua nao linear via funcao anonima
f_nl = @(x, u_val) [(-ra*x(1) - kb*x(3) + u_val) / la;
                     x(3);
                    (k*(x(1)^2) - b*x(3)) / jm];

% Simulacao da planta nao linear com subpassos RK4
x_nl = zeros(3, N);
x_nl(:, 1) = x0;
y_nl_med = zeros(1, N);
y_nl_med(1) = Cd * x_nl(:, 1) + sqrt(R_63) * randn;

n_sub = 10;
dt = Ts / n_sub;

for n = 1:N-1
    cur = x_nl(:, n);
    for s = 1:n_sub
        k1 = f_nl(cur, u_63(n));
        k2 = f_nl(cur + 0.5*dt*k1, u_63(n));
        k3 = f_nl(cur + 0.5*dt*k2, u_63(n));
        k4 = f_nl(cur + dt*k3, u_63(n));
        cur = cur + (dt/6) * (k1 + 2*k2 + 2*k3 + k4);
    end
    x_nl(:, n+1) = cur + sqrt(diag(Q_63)) .* randn(3, 1);
    y_nl_med(n+1) = Cd * x_nl(:, n+1) + sqrt(R_63) * randn;
end
w_nl_true = Cd * x_nl;

% 1) FK Linear (com Ad_lin, Bd_lin em torno do ponto nominal)
x_fkl_63 = zeros(3, N);
x_fkl_63(:, 1) = x0;
P_l = eye(3);
for n = 1:N-1
    dx_n = x_fkl_63(:, n) - x0;
    du_n = u_63(n) - u0;
    dx_pred = Ad_lin * dx_n + Bd_lin * du_n;
    x_pred = x0 + dx_pred;
    P_pred = Ad_lin * P_l * Ad_lin' + Q_63;

    S = Cd * P_pred * Cd' + R_63;
    K = (P_pred * Cd') / S;
    inov = y_nl_med(n+1) - Cd * x_pred;

    x_fkl_63(:, n+1) = x_pred + K * inov;
    P_l = (eye(3) - K * Cd) * P_pred;
    P_l = 0.5 * (P_l + P_l');
end
w_fkl_63 = Cd * x_fkl_63;

% 2) FKE (propagacao nao linear + Jacobiana atualizada a cada passo)
x_fke_63 = zeros(3, N);
x_fke_63(:, 1) = x0;
P_e = eye(3);
for n = 1:N-1
    cur = x_fke_63(:, n);
    for s = 1:n_sub
        k1 = f_nl(cur, u_63(n));
        k2 = f_nl(cur + 0.5*dt*k1, u_63(n));
        k3 = f_nl(cur + 0.5*dt*k2, u_63(n));
        k4 = f_nl(cur + dt*k3, u_63(n));
        cur = cur + (dt/6) * (k1 + 2*k2 + 2*k3 + k4);
    end
    x_pred = cur;

    ia_hat = x_fke_63(1, n);
    Ac_hat = [-ra/la,          0, -kb/la;
               0,               0,  1;
               2*k*ia_hat/jm,   0, -b/jm];
    Fd = eye(3) + Ts * Ac_hat;
    P_pred = Fd * P_e * Fd' + Q_63;

    S = Cd * P_pred * Cd' + R_63;
    K = (P_pred * Cd') / S;
    inov = y_nl_med(n+1) - Cd * x_pred;

    x_fke_63(:, n+1) = x_pred + K * inov;
    P_e = (eye(3) - K * Cd) * P_pred;
    P_e = 0.5 * (P_e + P_e');
end
w_fke_63 = Cd * x_fke_63;

rmse_fkl = sqrt(mean((w_fkl_63 - w_nl_true).^2));
rmse_fke = sqrt(mean((w_fke_63 - w_nl_true).^2));

fprintf('\n=== ITEM 6.3 - Desempenho (RMSE em rad/s) ===\n');
fprintf('RMSE FK Linear : %.6f rad/s\n', rmse_fkl);
fprintf('RMSE FKE       : %.6f rad/s\n', rmse_fke);

figure('Name', '6.3 - FK Linear vs FKE (Torque Nao Linear)');
subplot(2,1,1); hold on; grid on;
plot(t, w_nl_true, 'k', 'LineWidth', 1.6, 'DisplayName', '\omega real (nao linear)');
plot(t, w_fkl_63, 'b--', 'LineWidth', 1.3, 'DisplayName', sprintf('FK Linear (RMSE=%.4f)', rmse_fkl));
plot(t, w_fke_63, 'r-.', 'LineWidth', 1.3, 'DisplayName', sprintf('FKE (RMSE=%.4f)', rmse_fke));
xlabel('Tempo [s]'); ylabel('Velocidade \omega [rad/s]');
title('Comparacao de Estimacao de Velocidade: FK Linear vs. FKE');
legend('Location', 'best');

subplot(2,1,2); hold on; grid on;
plot(t, abs(w_fkl_63 - w_nl_true), 'b', 'LineWidth', 1.2, 'DisplayName', 'Erro abs FK Linear');
plot(t, abs(w_fke_63 - w_nl_true), 'r', 'LineWidth', 1.2, 'DisplayName', 'Erro abs FKE');
xlabel('Tempo [s]'); ylabel('Erro Absoluto [rad/s]');
title('Evolucao do Erro Absoluto em Relacao a \omega_{real}');
legend('Location', 'best');