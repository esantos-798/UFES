%% Questao 5 - Estimador Estendido de MQ Recursivo (MQER) com Variacao de B3*
% Baseado em MQRestendido.m e Aguirre (3a ed., Cap. 7)

clearvars -except ID sbpa A3 B3 C3; clc;

if ~exist('ID', 'var')
    ID = 5;
end

delta = 1;
tf = 499; % N = 500 amostras para observar a transicao em k = 200 e o regime posterior
t = 0:delta:tf;
N = length(t);

% Entrada binaria aleatoria (mesma estrutura do item 1.1)
rng(ID);
alfa = 0.5;
sna = rand(size(t));
sbpa = ones(size(t));
sbpa(sna <= alfa) = -1;
u = sbpa(:);

% Polinomios reais ARMAX via polifun3(ID)
[A3, B3, C3] = polifun3(ID); % Para ID=5: A3=[1 0.7 0.25 0.039], B3=[1 -0.8], C3=[1 0.1]
a_ruido = sqrt(0.1 * ID) * randn(N, 1);

% Parametro variante: a partir da amostra k = 200, B3* = 1.5 * B3
B3_star = 1.5 * B3;

na = length(A3) - 1; % 3
nb = length(B3);     % 2 (correspondente a [b0, b1])
nc = length(C3) - 1; % 1 (correspondente a [c1])

% Simulacao do processo ARMAX variante no tempo
y = zeros(N, 1);
e_ma = zeros(N, 1);
for k = 4:N
    e_ma(k) = a_ruido(k) + C3(2:end) * a_ruido(k-1:-1:k-nc);
    B_cur = B3;
    if k >= 200
        B_cur = B3_star;
    end
    y(k) = -A3(2:end)*y(k-1:-1:k-na) + B_cur(1)*u(k) + B_cur(2)*u(k-1) + e_ma(k);
end

% Comparacao entre MQER com lambda = 1.00 (sem esquecimento) e lambda = 0.96
lambdas_q5 = [1.00, 0.96];
n_par = na + nb + nc; % [a1, a2, a3, b0, b1, c1] -> 6 parametros
hist_q5 = zeros(N, n_par, numel(lambdas_q5));

for idx_l = 1:numel(lambdas_q5)
    lam = lambdas_q5(idx_l);
    theta = zeros(n_par, 1);
    P = 1e3 * eye(n_par);
    w = zeros(N, 1); % residuo a posteriori (analogo a w(t) em MQRestendido.m)

    for k = 4:N
        phi = [-y(k-1); -y(k-2); -y(k-3); u(k); u(k-1); w(k-1)];
        erro = y(k) - theta' * phi;
        K = (P * phi) / (lam + phi' * P * phi);
        theta = theta + K * erro;
        P = (P - K * phi' * P) / lam;
        w(k) = y(k) - theta' * phi;
        hist_q5(k, :, idx_l) = theta';
    end
end

% Curva de referencia de b0 e b1 antes e apos k = 200
b0_ref = [B3(1)*ones(1, 199), B3_star(1)*ones(1, N-199)];
b1_ref = [B3(2)*ones(1, 199), B3_star(2)*ones(1, N-199)];

figure('Name', 'Questao 5 - MQE Recursivo com Mudanca em B3* (k = 200)');
subplot(2,1,1); hold on; grid on;
plot(1:N, hist_q5(:, 4, 1), '--', 'LineWidth', 1.2, 'DisplayName', 'b_0 MQER (\lambda = 1.00)');
plot(1:N, hist_q5(:, 4, 2), 'b',   'LineWidth', 1.3, 'DisplayName', 'b_0 MQER (\lambda = 0.96)');
plot(1:N, b0_ref, '-r', 'LineWidth', 1.5, 'DisplayName', 'b_0 / b_0^* Real');
title('Convergencia e Rastreamento de b_0 / b_0^* (transicao em k = 200)');
xlabel('Amostra k'); ylabel('b_0'); legend('Location', 'best');

subplot(2,1,2); hold on; grid on;
plot(1:N, hist_q5(:, 5, 1), '--', 'LineWidth', 1.2, 'DisplayName', 'b_1 MQER (\lambda = 1.00)');
plot(1:N, hist_q5(:, 5, 2), 'b',   'LineWidth', 1.3, 'DisplayName', 'b_1 MQER (\lambda = 0.96)');
plot(1:N, b1_ref, '-r', 'LineWidth', 1.5, 'DisplayName', 'b_1 / b_1^* Real');
title('Convergencia e Rastreamento de b_1 / b_1^* (transicao em k = 200)');
xlabel('Amostra k'); ylabel('b_1'); legend('Location', 'best');

fprintf('\n=== Estimativas Finais (k = %d) para MQER (lambda = 0.96) ===\n', N);
disp('A_els final:'); disp([1, hist_q5(N, 1:3, 2)]);
disp('B_els final:'); disp(hist_q5(N, 4:5, 2));
disp('C_els final:'); disp([1, hist_q5(N, 6, 2)]);