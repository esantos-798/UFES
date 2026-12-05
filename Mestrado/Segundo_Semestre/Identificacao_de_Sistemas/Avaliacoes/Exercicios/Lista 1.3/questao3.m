%% Questao 3 - Estimadores Recursivos com Mudancas Parametricas (ID = 5)
% 3.1: MQR Padrao (ruido branco e(k) = a(k))
% 3.2: MQR Padrao (ruido colorido e(k) = a(k)/D2(q))
% 3.3: MQR com Variavel Instrumental (IV) para ruido colorido
% 3.4: MQR Generalizado (GMQ recursivo) para ruido colorido

clear; clc; close all;
rng(5);

ID = 5;
[A2, B2, D2] = polifun2(ID); % A2=[1 a1 a2 a3], B2=[1 b0 0], D2=[1 d1 ...]

N = 500;
delta = 1;
t = (0:N-1) * delta;

% Entrada binaria aleatoria (SBPA)
sna = rand(1, N);
u = ones(1, N);
u(sna <= 0.5) = -1;

% Ruido branco a(k) e filtro colorido 1/D2(q)
sigma_a = sqrt(0.1 * ID);
a = sigma_a * randn(1, N);
d1 = 0.5^(ID/10);
e_color = zeros(1, N);
for k = 2:N
    e_color(k) = d1 * e_color(k-1) + a(k);
end

% Geracao da saida y(k) com mudancas em k = 200 (A2*) e k = 300 (B2*)
y_white = zeros(1, N);
y_color = zeros(1, N);
a1_true = zeros(1, N);
b0_true = zeros(1, N);

for k = 4:N
    if k < 200
        a1_k = A2(2);
    else
        a1_k = A2(2) / 2;
    end
    a2_k = A2(3);
    a3_k = A2(4);

    if k < 300
        b0_k = B2(2);
    else
        b0_k = 1.5 * B2(2);
    end

    a1_true(k) = a1_k;
    b0_true(k) = b0_k;

    % Modelo com B2=[1 b0 0] -> u(k), u(k-1), u(k-2)
    dyn_y = -a1_k * y_white(k-1) - a2_k * y_white(k-2) - a3_k * y_white(k-3) ...
          + B2(1) * u(k) + b0_k * u(k-1) + B2(3) * u(k-2);
    y_white(k) = dyn_y + a(k);

    dyn_yc = -a1_k * y_color(k-1) - a2_k * y_color(k-2) - a3_k * y_color(k-3) ...
           + B2(1) * u(k) + b0_k * u(k-1) + B2(3) * u(k-2);
    y_color(k) = dyn_yc + e_color(k);
end

% 6 valores de lambda em [1; 0.9] incluindo 1 e 0.9
lambdas = [1.00, 0.98, 0.96, 0.94, 0.92, 0.90];

% Execucao dos 4 subitens
[a1_31, b0_31] = rodar_mqr(y_white, u, B2, lambdas);
[a1_32, b0_32] = rodar_mqr(y_color, u, B2, lambdas);
[a1_33, b0_33] = rodar_mqr_iv(y_color, u, B2, lambdas);
[a1_34, b0_34] = rodar_mqrg(y_color, u, B2, d1, lambdas);

plotar_questao3('MQR Padrao (Ruido Branco)', t, a1_31, b0_31, a1_true, b0_true, lambdas);
plotar_questao3('MQR Padrao (Ruido Colorido)', t, a1_32, b0_32, a1_true, b0_true, lambdas);
plotar_questao3('MQR Variavel Instrumental (Ruido Colorido)', t, a1_33, b0_33, a1_true, b0_true, lambdas);
plotar_questao3('MQR Generalizado (Ruido Colorido)', t, a1_34, b0_34, a1_true, b0_true, lambdas);

%% --- Funcoes auxiliares ---
function [a1_hist, b0_hist] = rodar_mqr(y, u, B2, lambdas)
    N = length(y); nL = length(lambdas);
    a1_hist = zeros(nL, N); b0_hist = zeros(nL, N);
    for l = 1:nL
        lam = lambdas(l);
        theta = zeros(4, 1);
        P = 1e3 * eye(4);
        for k = 4:N
            y_adj = y(k) - (B2(1)*u(k) + B2(3)*u(k-2));
            phi = [-y(k-1); -y(k-2); -y(k-3); u(k-1)];
            denom = lam + phi' * P * phi;
            K = (P * phi) / denom;
            err = y_adj - phi' * theta;
            theta = theta + K * err;
            P = (P - K * phi' * P) / lam;
            a1_hist(l, k) = theta(1);
            b0_hist(l, k) = theta(4);
        end
    end
end

function [a1_hist, b0_hist] = rodar_mqr_iv(y, u, B2, lambdas)
    N = length(y); nL = length(lambdas);
    a1_hist = zeros(nL, N); b0_hist = zeros(nL, N);

    z = zeros(1, N);
    for k = 4:N
        z(k) = 0.5 * z(k-1) + 0.5 * u(k-1);
    end

    for l = 1:nL
        lam = lambdas(l);
        theta = zeros(4, 1);
        P = 1.0 * eye(4);
        for k = 4:N
            y_adj = y(k) - (B2(1)*u(k) + B2(3)*u(k-2));
            phi = [-y(k-1); -y(k-2); -y(k-3); u(k-1)];
            psi = [-z(k-1); -z(k-2); -z(k-3); u(k-1)];

            P_psi = P * psi;
            denom = lam + phi' * P_psi;
            if abs(denom) < 0.5
                denom = sign(denom + eps) * 0.5;
            end
            K = P_psi / denom;

            delta_theta = K * (y_adj - phi' * theta);
            if norm(delta_theta) > 1.0
                delta_theta = 1.0 * (delta_theta / norm(delta_theta));
            end
            theta = theta + delta_theta;

            P = (P - K * (phi' * P)) / lam;
            P = 0.5 * (P + P') + 1e-4 * eye(4);
            if norm(P, 'fro') > 50
                P = 50 * (P / norm(P, 'fro'));
            end

            a1_hist(l, k) = theta(1);
            b0_hist(l, k) = theta(4);
        end
    end
end

function [a1_hist, b0_hist] = rodar_mqrg(y, u, B2, d1, lambdas)
    N = length(y); nL = length(lambdas);
    a1_hist = zeros(nL, N); b0_hist = zeros(nL, N);
    for l = 1:nL
        lam = lambdas(l);
        theta = zeros(4, 1);
        P = 1e3 * eye(4);
        for k = 5:N
            % Filtro descorrelacionador aproximado (1 - d1*q^-1)
            yf_k   = y(k)   - d1 * y(k-1);
            yf_1   = y(k-1) - d1 * y(k-2);
            yf_2   = y(k-2) - d1 * y(k-3);
            yf_3   = y(k-3) - d1 * y(k-4);
            uf_0   = u(k)   - d1 * u(k-1);
            uf_1   = u(k-1) - d1 * u(k-2);
            uf_2   = u(k-2) - d1 * u(k-3);

            y_adj = yf_k - (B2(1)*uf_0 + B2(3)*uf_2);
            phi = [-yf_1; -yf_2; -yf_3; uf_1];
            denom = lam + phi' * P * phi;
            K = (P * phi) / denom;
            err = y_adj - phi' * theta;
            theta = theta + K * err;
            P = (P - K * phi' * P) / lam;
            a1_hist(l, k) = theta(1);
            b0_hist(l, k) = theta(4);
        end
    end
end

function plotar_questao3(titulo, t, a1_h, b0_h, a1_true, b0_true, lambdas)
    figure('Name', titulo);
    subplot(2,1,1); hold on; grid on;
    for l = 1:length(lambdas)
        plot(t, a1_h(l,:), 'DisplayName', sprintf('\\lambda = %.2f', lambdas(l)));
    end
    plot(t, a1_true, 'k--', 'LineWidth', 1.6, 'DisplayName', 'a_1 real (muda em k=200)');
    xlabel('Amostra / Tempo'); ylabel('a_1');
    title([titulo ' - Convergencia de a_1^*']);
    legend('Location', 'best');

    subplot(2,1,2); hold on; grid on;
    for l = 1:length(lambdas)
        plot(t, b0_h(l,:), 'DisplayName', sprintf('\\lambda = %.2f', lambdas(l)));
    end
    plot(t, b0_true, 'k--', 'LineWidth', 1.6, 'DisplayName', 'b_0 real (muda em k=300)');
    xlabel('Amostra / Tempo'); ylabel('b_0');
    title([titulo ' - Convergencia de b_0^*']);
    legend('Location', 'best');
end