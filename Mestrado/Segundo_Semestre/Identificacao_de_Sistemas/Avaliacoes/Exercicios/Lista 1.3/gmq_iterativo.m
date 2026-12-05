%% 
%% Item 2.3 - Estimador Generalizado de Minimos Quadrados (GMQ Iterativo)
% Pressupoe que ID, sbpa, t, A2, B2, D2 e y2 ja existem no workspace (dos itens 2.1 e 2.2)

N = length(y2);
na = 3;
nb = 2; % corresponde a [b0, b1] quando nk = 0, conforme item 2.2
nd = length(D2) - 1; % ordem do filtro AR de ruido D2 (tipicamente nd = 1)
if nd < 1
    nd = 1;
end

% Funcao auxiliar local para montar regressao MQ (nk = 0)
% theta = [a1; a2; a3; b0; b1] com y(k) = -a1*y(k-1) - a2*y(k-2) - a3*y(k-3) + b0*u(k) + b1*u(k-1)
u_in = sbpa(:);
y_in = y2(:);

% Estimativa inicial por MQ padrao (equivalente ao arx com nk = 0)
[theta_ab, ~] = estima_mq_arx(y_in, u_in, na, nb);

n_iter = 15; % numero de iteracoes do GMQ (conforme algoritmo iterativo do Aguirre, p. 296)
D_hat = [1, zeros(1, nd)];

for it = 1:n_iter
    % 1. Calcula o erro de equacao xi(k) usando a estimativa atual de A e B
    A_hat = [1, theta_ab(1:na)'];
    B_hat = theta_ab(na+1:end)';
    
    xi = zeros(N, 1);
    for k = (na+1):N
        y_past = y_in(k-1:-1:k-na);
        u_curr_past = u_in(k:-1:k-nb+1);
        xi(k) = y_in(k) + A_hat(2:end) * y_past - B_hat * u_curr_past;
    end
    
    % 2. Estima o filtro AR D_hat(q) sobre o residuo xi(k) via MQ
    % Modelo AR: xi(k) + d1*xi(k-1) + ... + d_nd*xi(k-nd) = a_hat(k)
    [theta_d, ~] = estima_mq_ar(xi, nd);
    D_hat = [1, theta_d'];
    
    % 3. Filtra y e u pelo filtro D_hat(q): yf = D_hat(q)*y , uf = D_hat(q)*u
    yf = filter(D_hat, 1, y_in);
    uf = filter(D_hat, 1, u_in);
    
    % 4. Reestima os parametros de A e B por MQ nos sinais filtrados
    [theta_ab, ~] = estima_mq_arx(yf, uf, na, nb);
end

A_gmq = [1, theta_ab(1:na)'];
B_gmq = theta_ab(na+1:end)';

disp('--- Resultado GMQ (1 estimativa) ---');
disp('A2 real:  '); disp(A2);
disp('A_gmq:    '); disp(A_gmq);
disp('B2 real:  '); disp(B2);
disp('B_gmq:    '); disp(B_gmq);
disp('D2 real:  '); disp(D2);
disp('D_hat:    '); disp(D_hat);

% Simulacao comparativa da saida deterministica/filtrada ou com ruido
yy_gmq = zeros(N, 1);
for k = (na+1):N
    y_past = yy_gmq(k-1:-1:k-na);
    u_curr_past = u_in(k:-1:k-nb+1);
    yy_gmq(k) = -A_gmq(2:end) * y_past + B_gmq * u_curr_past;
end

figure;
plot(t, y_in, 'b', t, yy_gmq, 'r', 'LineWidth', 1.2);
legend('Saida simulada real (y2)', 'Saida modelo GMQ');
xlabel('Tempo (s)');
ylabel('Saida');
title('Comparacao da saida real vs. modelo estimado (GMQ)');
grid on;

%% Funcoes locais de apoio
function [theta, phi_mat] = estima_mq_arx(y, u, na, nb)
    N = length(y);
    k0 = max(na + 1, nb);
    M = N - k0 + 1;
    Phi = zeros(M, na + nb);
    Y = y(k0:N);
    idx = 1;
    for k = k0:N
        Phi(idx, 1:na) = -y(k-1:-1:k-na)';
        Phi(idx, na+1:na+nb) = u(k:-1:k-nb+1)';
        idx = idx + 1;
    end
    theta = (Phi' * Phi) \ (Phi' * Y);
    phi_mat = Phi;
end

function [theta_d, Phi_d] = estima_mq_ar(x, nd)
    N = length(x);
    k0 = nd + 1;
    M = N - k0 + 1;
    Phi_d = zeros(M, nd);
    Y_d = x(k0:N);
    idx = 1;
    for k = k0:N
        Phi_d(idx, :) = -x(k-1:-1:k-nd)';
        idx = idx + 1;
    end
    theta_d = (Phi_d' * Phi_d) \ (Phi_d' * Y_d);
end