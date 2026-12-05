%% Questao 4 - Estimador Estendido de MQ (MQE / ELS) em Processo ARMAX
% Baseado no Exemplo 7.4.1 de Aguirre (3a ed.) e no enunciado da Questao 4

clearvars -except ID sbpa t A2 B2 D2 y2; clc;

if ~exist('ID', 'var')
    ID = 5;
end
if ~exist('sbpa', 'var') || ~exist('t', 'var')
    delta = 1; tf = 100;
    t = 0:delta:tf;
    rng(ID);
    sna = rand(size(t));
    sbpa = ones(size(t));
    sbpa(sna <= 0.5) = -1;
end

[A3, B3, C3] = polifun3(ID);
model3 = poly2th(A3, B3, C3, [1], [1]);
x2 = length(sbpa);
rng(ID);
a = sqrt(0.1 * ID) * randn(x2, 1);
y3 = idsim([sbpa(:), a], model3);
y3 = y3(:);
u3 = sbpa(:);

na = length(A3) - 1; % 3
nb = length(B3);     % 2 (correspondente a [b0, b1] com nk = 0, conforme padrao da lista)
nc_real = length(C3) - 1; % 1

k0 = max([na + 1, nb, 4]);

% 1. MQ Padrao (nc = 0): ignora a componente MA do ruido
Phi_0 = zeros(x2 - k0 + 1, na + nb);
Y_vec = y3(k0:x2);
idx = 1;
for k = k0:x2
    Phi_0(idx, 1:na) = -y3(k-1:-1:k-na)';
    Phi_0(idx, na+1:na+nb) = u3(k:-1:k-nb+1)';
    idx = idx + 1;
end
theta_0 = (Phi_0' * Phi_0) \ (Phi_0' * Y_vec);
A_mq = [1, theta_0(1:na)'];
B_mq = theta_0(na+1:na+nb)';

% Residuo inicial para inicializar o MQE
eps_hat = zeros(x2, 1);
for k = k0:x2
    eps_hat(k) = y3(k) + A_mq(2:end)*y3(k-1:-1:k-na) - B_mq*u3(k:-1:k-nb+1);
end

% 2. MQ Estendido (MQE) variando a ordem do ruido nc = 1, 2, 3
ordens_nc = [1, 2, 3];
n_iter = 15;

disp('=== Polinomios Reais (polifun3) ===');
disp('A3 real:'); disp(A3);
disp('B3 real:'); disp(B3);
disp('C3 real:'); disp(C3);

disp('=== MQ Padrao (nc = 0) ===');
disp('A_mq:'); disp(A_mq);
disp('B_mq:'); disp(B_mq);

for idx_c = 1:numel(ordens_nc)
    nc = ordens_nc(idx_c);
    k_c = max([na + 1, nb, nc + 1]);
    eps_cur = eps_hat;
    A_els = A_mq;
    B_els = B_mq;
    C_els = [1, zeros(1, nc)];

    for it = 1:n_iter
        rows = (k_c:x2)';
        M = numel(rows);
        Phi_e = zeros(M, na + nb + nc);
        Y_e = y3(rows);

        for r = 1:M
            k = rows(r);
            Phi_e(r, 1:na) = -y3(k-1:-1:k-na)';
            Phi_e(r, na+1:na+nb) = u3(k:-1:k-nb+1)';
            Phi_e(r, na+nb+1:na+nb+nc) = eps_cur(k-1:-1:k-nc)';
        end

        theta_e = (Phi_e' * Phi_e) \ (Phi_e' * Y_e);
        A_els = [1, theta_e(1:na)'];
        B_els = theta_e(na+1:na+nb)';
        C_els = [1, theta_e(na+nb+1:end)'];

        for k = k_c:x2
            c_term = C_els(2:end) * eps_cur(k-1:-1:k-nc);
            eps_cur(k) = y3(k) + A_els(2:end)*y3(k-1:-1:k-na) ...
                         - B_els*u3(k:-1:k-nb+1) - c_term;
        end
    end

    fprintf('\n=== MQ Estendido (nc = %d) ===\n', nc);
    disp('A_els:'); disp(A_els);
    disp('B_els:'); disp(B_els);
    disp('C_els:'); disp(C_els);
end

% Simulacao comparativa da saida deterministica vs. saida real y3
yy_real_mod = zeros(x2, 1);
for k = (na+1):x2
    yy_real_mod(k) = -A3(2:end)*yy_real_mod(k-1:-1:k-na) + B3(1)*u3(k) + B3(2)*u3(k-1);
end

figure('Name', 'Questao 4 - Saida y3 vs. Dinamica do Modelo');
plot(t, y3, 'b', 'LineWidth', 1.1); hold on; grid on;
plot(t, yy_real_mod, 'r', 'LineWidth', 1.2);
legend('Saida simulada ARMAX (y3)', 'Saida deterministica (A3, B3)', 'Location', 'best');
xlabel('Tempo (s)'); ylabel('Saida');
title('Processo ARMAX (ID = 5)');