%% Questao 3.3 - MQR com Variavel Instrumental (adaptado de MQRinstrumental.m)
% Pressupoe que ID, A2, B2, D2 e sbpa ja existem no workspace

amostra_A = 200;
amostra_B = 300;
N = max(length(sbpa), 450);

rng(ID);
u_vec = sign(rand(N, 1) - 0.5);
u_vec(u_vec == 0) = 1;

a_vec = sqrt(0.1 * ID) * randn(N, 1);
e_vec = filter(1, D2, a_vec); % e(k) = (1 / D2(q)) * a(k)

% Simulacao da planta variante no tempo (mudancas em k=200 e k=300)
y_real = zeros(N, 1);
a1_real_hist = zeros(N, 1);
b0_real_hist = zeros(N, 1);

for k = 1:N
    A_curr = A2; % [1, a1, a2, a3]
    B_curr = B2; % [1, b0, 0]
    if k >= amostra_A
        A_curr(2) = A2(2) / 2; % a1* = a1 / 2
    end
    if k >= amostra_B
        B_curr = [1, (3 * B2(2)) / 2, 0]; % b0* = 3*b0 / 2
    end

    a1_real_hist(k) = A_curr(2);
    b0_real_hist(k) = B_curr(2);

    sy = 0;
    for i = 1:min(3, k-1)
        sy = sy - A_curr(i+1) * y_real(k-i);
    end
    su = 0;
    for j = 0:min(length(B_curr)-1, k-1)
        su = su + B_curr(j+1) * u_vec(k-j);
    end
    y_real(k) = sy + su + e_vec(k);
end

% Testando os mesmos fatores de esquecimento lambda em [0.9, 1]
lambdas = [1.0, 0.98, 0.96, 0.94, 0.92, 0.90];
a1_iv = zeros(length(lambdas), N);
b0_iv = zeros(length(lambdas), N);

for idx_l = 1:length(lambdas)
    lam = lambdas(idx_l);
    P = 1000 * eye(6, 6);
    teta = zeros(6, 1); % [a1; a2; a3; b_neg1; b0; b1]

    for k = 6:N
        fi   = [-y_real(k-1); -y_real(k-2); -y_real(k-3); u_vec(k); u_vec(k-1); u_vec(k-2)];
        zeta = [u_vec(k); u_vec(k-1); u_vec(k-2); u_vec(k-3); u_vec(k-4); u_vec(k-5)];

        erro = y_real(k) - teta' * fi;
        K_g  = (P * zeta) / (lam + fi' * P * zeta);
        teta = teta + K_g * erro;
        P    = (P - K_g * fi' * P) / lam;

        a1_iv(idx_l, k) = teta(1);
        b0_iv(idx_l, k) = teta(5);
    end
end

figure('Name', 'Questao 3.3 - MQR Variavel Instrumental');
subplot(2, 1, 1);
plot(1:N, a1_iv', 'LineWidth', 1.1); hold on;
plot(1:N, a1_real_hist, 'k--', 'LineWidth', 1.6);
title('MQR Variavel Instrumental: a_1 / a_1^*');
xlabel('Amostragem (k)'); ylabel('a_1');
leg_str = [arrayfun(@(l) sprintf('\\lambda = %.2f', l), lambdas, 'UniformOutput', false), {'Real'}];
legend(leg_str, 'Location', 'best'); grid on;

subplot(2, 1, 2);
plot(1:N, b0_iv', 'LineWidth', 1.1); hold on;
plot(1:N, b0_real_hist, 'k--', 'LineWidth', 1.6);
title('MQR Variavel Instrumental: b_0 / b_0^*');
xlabel('Amostragem (k)'); ylabel('b_0');
legend(leg_str, 'Location', 'best'); grid on;