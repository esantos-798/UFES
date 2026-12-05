%% Questoes 6.2 e 6.3 - ID = 5
ID = 5;
dados = dadosmotor(ID); % ou dadosmotor(ID) conforme sua funcao
ra = dados(1);
la = dados(2);
kb = dados(3);
jm = dados(4);
km = dados(5); % cte da mola no dadosmotor.m
b  = dados(6);

Ts = 0.01;
N  = 50; % 0.50 s; aumente com cautela pois o termo ia^2 em malha aberta pode divergir
t  = (0:N-1)' * Ts;
u  = 30 * ones(N, 1);

% Ajuste k_torque e ponto nominal (x0, u0) conforme o teste desejado
k_torque = 0.05;
u0 = 30;
x0 = [1.0; 0.0; 0.0]; % [ia0; theta0; w0]

caso = 'c';

% 6.2 - Linearizacao em torno de (x0, u0)
A_lin = [-ra/la,              0,  -kb/la;
          0,                  0,   1;
          2*k_torque*x0(1)/jm, 0,  -b/jm];
B_lin = [1/la; 0; 0];
Cd    = [0, 0, 1]; % velocidade x3 (mude para [0 0 1; 0 1 0] se usar y=[x3; x2])

sys_d_lin = c2d(ss(A_lin, B_lin, Cd, 0), Ts, 'zoh');
Ad_lin = sys_d_lin.A;
Bd_lin = sys_d_lin.B;

% Dinamica discreta nao linear via RK4
f_cont = @(x, uk) [(-ra*x(1) - kb*x(3) + uk)/la;
                    x(3);
                    (k_torque*x(1)^2 - b*x(3))/jm];
f_disc = @(x, uk) rk4_step(f_cont, x, uk, Ts, 4);

% 6.3 - Simulacao FK Linear vs EKF (exemplo: Caso a -> Q = 0.01*ID, R = 0.01*ID)
if caso == 'a'
    Q = 0.01 * ID
    R = 0.01 * ID
end
if caso == 'b'
    Q = 0.01 * ID
    R = 1.00 * ID
end
if caso == 'c'
    Q = 1.00 * ID
    R = 0.01 * ID
end
G = Bd_lin;

rng(ID, 'twister');
w = sqrt(Q) * randn(N, 1);
v = sqrt(R) * randn(N, 1);

x_real = zeros(3, 1);
dx_kf  = zeros(3, 1);
P_kf   = G * Q * G';
x_ekf  = zeros(3, 1);
P_ekf  = G * Q * G';

vel_real = zeros(N, 1);
vel_kf   = zeros(N, 1);
vel_ekf  = zeros(N, 1);

vel_real(1) = Cd * x_real;
vel_kf(1)   = Cd * (x0 + dx_kf);
vel_ekf(1)  = Cd * x_ekf;

for k_idx = 1:(N-1)
    x_real = f_disc(x_real, u(k_idx)) + G * w(k_idx);
    y_med  = Cd * x_real + v(k_idx+1);
    vel_real(k_idx+1) = Cd * x_real;

    % FK Linear (em desvios)
    dx_pred = Ad_lin * dx_kf + Bd_lin * (u(k_idx) - u0);
    Pp_kf   = Ad_lin * P_kf * Ad_lin' + G * Q * G';
    K_kf    = (Pp_kf * Cd') / (Cd * Pp_kf * Cd' + R);
    dx_kf   = dx_pred + K_kf * (y_med - Cd * (x0 + dx_pred));
    P_kf    = (eye(3) - K_kf * Cd) * Pp_kf;
    vel_kf(k_idx+1) = Cd * (x0 + dx_kf);

    % EKF
    x_pred_ekf = f_disc(x_ekf, u(k_idx));
    Fk     = num_jacobian(f_disc, x_ekf, u(k_idx));
    Pp_ekf = Fk * P_ekf * Fk' + G * Q * G';
    K_ekf  = (Pp_ekf * Cd') / (Cd * Pp_ekf * Cd' + R);
    x_ekf  = x_pred_ekf + K_ekf * (y_med - Cd * x_pred_ekf);
    P_ekf  = (eye(3) - K_ekf * Cd) * Pp_ekf;
    vel_ekf(k_idx+1) = Cd * x_ekf;
end

figure;
subplot(2,1,1);
plot(t, vel_real, 'k', 'LineWidth', 1.4); hold on;
plot(t, vel_kf, '--r', 'LineWidth', 1.2);
plot(t, vel_ekf, '-b', 'LineWidth', 1.2);
legend('Real', 'FK Linear', 'EKF', 'Location', 'best');
xlabel('Tempo (s)'); ylabel('Velocidade (rad/s)'); grid on;

subplot(2,1,2);
plot(t, abs(vel_kf - vel_real), '--r', 'LineWidth', 1.2); hold on;
plot(t, abs(vel_ekf - vel_real), '-b', 'LineWidth', 1.2);
legend('|FK Linear - Real|', '|EKF - Real|', 'Location', 'best');
xlabel('Tempo (s)'); ylabel('Erro abs. (rad/s)'); grid on;

function x_next = rk4_step(f, x, uk, dt, n_sub)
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

function J = num_jacobian(f_d, x, uk)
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