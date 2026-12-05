%% Questao 3.1 e 3.2 - MQR padrao com fator de esquecimento lambda
% Pressupoe que sbpa, ID, A2, B2 e D2 ja existem no workspace (da Questao 2)

u_base = sbpa(:);
N = length(u_base);
amostra_A = 200; % mudanca de A2 para A2* a partir da amostra 200
amostra_B = 300; % mudanca de B2 para B2* a partir da amostra 300

% Se N < 300, estende u_base com SBPA para permitir observar a mudanca na amostra 300
if N < amostra_B
    rng(ID);
    extra = sign(rand(amostra_B - N + 50, 1) - 0.5);
    extra(extra == 0) = 1;
    u_vec = [u_base; extra];
else
    u_vec = u_base;
end
N = length(u_vec);

% 6 valores de lambda em [0.9, 1], incluindo 1 e 0.9
lambdas = [1.0, 0.98, 0.96, 0.94, 0.92, 0.90];

% Escolha do cenario de ruido:
% modo_ruido = 1 -> Item 3.1: e(k) = a(k)
% modo_ruido = 2 -> Item 3.2: e(k) = (1 / D2(q)) * a(k)
modo_ruido = 2; % mude para 2 para o item 3.2

rng(ID);
a_vec = sqrt(0.1 * ID) * randn(N, 1);

if modo_ruido == 1
    e_vec = a_vec;
else
    e_vec = filter(1, D2, a_vec);
end

% Simulacao do processo com variacao parametrica em k=200 e k=300
% Estrutura baseada em A2 = [1, a1, a2, a3] e B2 = [b0, b1, ...]
na = 3;
nb = min(3, length(B2));
y_real = zeros(N, 1);
a1_real_hist = zeros(N, 1);
b0_real_hist = zeros(N, 1);

for k = 1:N
    A_curr = A2;
    B_curr = B2;
    if k >= amostra_A
        A_curr(2) = A2(2) / 2; % a1* = a1 / 2
    end
    if k >= amostra_B
        B_curr = [1, (3 * B2(min(2, length(B2)))) / 2, 0]; % B2* = [1, 3*b0/2, 0]
    end
    
    a1_real_hist(k) = A_curr(2);
    b0_real_hist(k) = B_curr(min(2, length(B_curr)));
    
    soma_y = 0;
    for i = 1:min(na, k-1)
        soma_y = soma_y - A_curr(i+1) * y_real(k-i);
    end
    
    soma_u = 0;
    for j = 0:min(length(B_curr)-1, k-1)
        soma_u = soma_u + B_curr(j+1) * u_vec(k-j);
    end
    
    y_real(k) = soma_y + soma_u + e_vec(k);
end

% Regressor com na saidas passadas e nb entradas (incluindo u(k), u(k-1), u(k-2))
n_param = na + nb;
k0 = max(na + 1, nb);

a1_est = zeros(length(lambdas), N);
b0_est = zeros(length(lambdas), N);

for idx_l = 1:length(lambdas)
    lam = lambdas(idx_l);
    P = 1000 * eye(n_param);
    teta = zeros(n_param, 1);
    
    for k = k0:N
        fi = [-y_real(k-1:-1:k-na); u_vec(k:-1:k-nb+1)];
        erro = y_real(k) - teta' * fi;
        K_ganho = (P * fi) / (lam + fi' * P * fi);
        teta = teta + K_ganho * erro;
        P = (P - K_ganho * fi' * P) / lam;
        
        a1_est(idx_l, k) = teta(1);
        b0_est(idx_l, k) = teta(na + 2); % corresponde ao 2.o elemento de B2*
    end
end

figure('Name', sprintf('MQR Padrao - Caso %d', modo_ruido));
subplot(2, 1, 1);
plot(1:N, a1_est(:, :)', 'LineWidth', 1.1); hold on;
plot(1:N, a1_real_hist, 'k--', 'LineWidth', 1.5);
title(sprintf('Evolucao de a_1 / a_1^* (Modo %d)', modo_ruido));
xlabel('Amostragem (k)'); ylabel('a_1');
leg_str = [arrayfun(@(l) sprintf('\\lambda = %.2f', l), lambdas, 'UniformOutput', false), {'Real'}];
legend(leg_str, 'Location', 'best'); grid on;

subplot(2, 1, 2);
plot(1:N, b0_est(:, :)', 'LineWidth', 1.1); hold on;
plot(1:N, b0_real_hist, 'k--', 'LineWidth', 1.5);
title(sprintf('Evolucao de b_0 / b_0^* (Modo %d)', modo_ruido));
xlabel('Amostragem (k)'); ylabel('b_0');
legend(leg_str, 'Location', 'best'); grid on;