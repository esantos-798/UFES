%% Questao 6.3 - Comparacao EKF vs. Filtro de Kalman Linear (3 casos)
if ~exist('ID', 'var')
    if exist('I', 'var')
        ID = I;
    else
        ID = 5;
    end
end

dados = dadosmotor(ID);
ra = dados(1);
la = dados(2);
kb = dados(3);
jm = dados(4);
km = dados(5);
b  = dados(6);

Ts   = 0.01;
N    = 500;
t    = (0:N-1)' * Ts;
u    = 30 * ones(N, 1);
k_nl = 0.02; % ajuste para o valor da lista (com k_nl = 1 e u = 30V o sistema explode em ~0.81s)

% Ponto de linearizacao para o FK linear
x1_0 = 1.0;  % ponto de linearizacao nao-nulo para manter sensibilidade em A_lin(3,1)
x2_0 = 0;
x3_0 = 0;
x0   = [x1_0; x2_0; x3_0];
u0   = 30;

A_lin = [-ra/la,          0, -kb/la;
          0,              0,  1;
          2*k_nl*x1_0/jm, 0, -b/jm];
B_lin = [1/la; 0; 0];
Cd    = [0, 0, 1];

sys_d_lin = c2d(ss(A_lin, B_lin, Cd, 0), Ts, 'zoh');
Ad_lin = sys_d_lin.A;
Bd_lin = sys_d_lin.B;

% Dinamica continua nao linear e passo discreto RK4
f_nl = @(x, uk) [(-ra*x(1) - kb*x(3) + uk)/la;
                  x(3);
                  (k_nl*x(1)^2 - b*x(3))/jm];

f_disc = @(x, uk) rk4_passo(f_nl, x, uk, Ts, 4);

casos(1).nome = 'Caso a: Q = 0.01*ID, R = 0.01*ID';
casos(1).Q = 0.01 * ID;
casos(1).R = 0.01 * ID;

casos(2).nome = 'Caso b: Q = 0.01*ID, R = 1.00*ID';
casos(2).Q = 0.01 * ID;
casos(2).R = 1.00 * ID;

casos(3).nome = 'Caso c: Q = 1.00*ID, R = 0.01*ID';
casos(3).Q = 1.00 * ID;
casos(3).R = 0.01 * ID;

G = Bd_lin;

for c = 1:length(casos)
    Q = casos(c).Q;
    R = casos(c).R;
    
    rng(ID, 'twister');
    w = sqrt(Q) * randn(N, 1);
    v = sqrt(R) * randn(N, 1);
    
    % Planta real nao linear (com ruido de processo) e referencia deterministica (sem ruido)
    x_real = zeros(3, 1);
    x_det  = zeros(3, 1);
    
    % Estados e covariancias: FK linear (em desvios) e EKF
    dx_kf  = zeros(3, 1);
    P_kf   = G * Q * G';
    
    x_ekf  = zeros(3, 1);
    P_ekf  = G * Q * G';
    
    vel_real = zeros(N, 1);
    vel_med  = zeros(N, 1);
    vel_kf   = zeros(N, 1);
    vel_ekf  = zeros(N, 1);
    
    vel_real(1) = Cd * x_det;
    vel_med(1)  = Cd * x_real + v(1);
    vel_kf(1)   = Cd * (x0 + dx_kf);
    vel_ekf(1)  = Cd * x_ekf;
    valido = isfinite(vel_real) & isfinite(vel_kf) & isfinite(vel_ekf);
    if any(valido)
        rmse_kf  = sqrt(mean((vel_kf(valido)  - vel_real(valido)).^2));
        rmse_ekf = sqrt(mean((vel_ekf(valido) - vel_real(valido)).^2));
    else
        rmse_kf = NaN; rmse_ekf = NaN;
    end
    
    fprintf('%s -> RMSE FK Linear: %.4f | RMSE EKF: %.4f\n', casos(c).nome, rmse_kf, rmse_ekf);
    for idx = 1:(N-1)
        % Simulacao da planta nao linear
        x_real = f_disc(x_real, u(idx)) + G * w(idx);
        x_det  = f_disc(x_det,  u(idx));
        
        vel_real(idx+1) = Cd * x_det;
        vel_med(idx+1)  = Cd * x_real + v(idx+1);
        
        % --- FK Linear (em desvios em torno de x0, u0) ---
        dx_pred = Ad_lin * dx_kf + Bd_lin * (u(idx) - u0);
        Pp_kf   = Ad_lin * P_kf * Ad_lin' + G * Q * G';
        K_kf    = (Pp_kf * Cd') / (Cd * Pp_kf * Cd' + R);
        y_pred_kf = Cd * (x0 + dx_pred);
        dx_kf   = dx_pred + K_kf * (vel_med(idx+1) - y_pred_kf);
        P_kf    = (eye(3) - K_kf * Cd) * Pp_kf;
        vel_kf(idx+1) = Cd * (x0 + dx_kf);
        
        % --- EKF ---
        x_pred_ekf = f_disc(x_ekf, u(idx));
        Fk = jacobiana_discreta(f_disc, x_ekf, u(idx));
        Pp_ekf = Fk * P_ekf * Fk' + G * Q * G';
        K_ekf  = (Pp_ekf * Cd') / (Cd * Pp_ekf * Cd' + R);
        x_ekf  = x_pred_ekf + K_ekf * (vel_med(idx+1) - Cd * x_pred_ekf);
        P_ekf  = (eye(3) - K_ekf * Cd) * Pp_ekf;
        vel_ekf(idx+1) = Cd * x_ekf;
    end
    
    err_kf_real  = abs(vel_kf  - vel_real);
    err_ekf_real = abs(vel_ekf - vel_real);
    
    figure('Name', ['EKF vs FK Linear - ' casos(c).nome]);
    sgtitle(['EKF vs FK Linear - ' casos(c).nome]);
    
    subplot(2, 1, 1);
    plot(t, vel_real, 'k', 'LineWidth', 1.4); hold on;
    plot(t, vel_kf, '--r', 'LineWidth', 1.2);
    plot(t, vel_ekf, '-b', 'LineWidth', 1.2);
    legend('Real (det.)', 'FK Linear', 'EKF', 'Location', 'best');
    title('Velocidade angular estimada vs. real');
    xlabel('Tempo (s)'); ylabel('Velocidade (rad/s)');
    grid on;
    
    subplot(2, 1, 2);
    plot(t, err_kf_real, '--r', 'LineWidth', 1.2); hold on;
    plot(t, err_ekf_real, '-b', 'LineWidth', 1.2);
    legend('|FK Linear - Real|', '|EKF - Real|', 'Location', 'best');
    title('Erro absoluto em relacao a velocidade real');
    xlabel('Tempo (s)'); ylabel('Erro abs. (rad/s)');
    grid on;
    
    fprintf('%s -> RMSE FK Linear: %.4f | RMSE EKF: %.4f\n', ...
        casos(c).nome, sqrt(mean((vel_kf - vel_real).^2)), sqrt(mean((vel_ekf - vel_real).^2)));
end

function x_next = rk4_passo(f, x, uk, dt, n_sub)
    h = dt / n_sub;
    x_next = x;
    for i = 1:n_sub
        k1 = f(x_next, uk);
        k2 = f(x_next + 0.5*h*k1, uk);
        k3 = f(x_next + 0.5*h*k2, uk);
        k4 = f(x_next + h*k3, uk);
        x_next = x_next + (h/6)*(k1 + 2*k2 + 2*k3 + k4);
    end
end

function J = jacobiana_discreta(f_d, x, uk)
    n = length(x);
    J = zeros(n, n);
    f0 = f_d(x, uk);
    for j = 1:n
        eps_j = 1e-7 * max(1, abs(x(j)));
        dx = zeros(n, 1);
        dx(j) = eps_j;
        J(:, j) = (f_d(x + dx, uk) - f0) / eps_j;
    end
end