%% Questao 5 - MQ Estendido Recursivo (adaptado de MQRestendido.m)
% Pressupoe que A3, B3, C3 e ID ja estao no workspace (da Questao 4)

N5 = 400;
amostra_mudanca = 200;
rng(ID);
u5 = sign(rand(N5, 1) - 0.5);
u5(u5 == 0) = 1;
a5 = sqrt(0.1 * ID) * randn(N5, 1);

na5 = length(A3) - 1;
nb5 = length(B3); % B3 = [1, b0] -> 2 parametros (u(k) e u(k-1))
nc5 = length(C3) - 1;

y5 = zeros(N5, 1);
b0_real_5 = zeros(N5, 1);

for k = 1:N5
    B_curr = B3;
    if k >= amostra_mudanca
        B_curr = [1, (3 * B3(2)) / 2]; % b0* = 3*b0 / 2
    end
    b0_real_5(k) = B_curr(2);

    sy = 0;
    for i = 1:min(na5, k-1)
        sy = sy - A3(i+1) * y5(k-i);
    end
    su = 0;
    for j = 0:min(length(B_curr)-1, k-1)
        su = su + B_curr(j+1) * u5(k-j);
    end
    sc = a5(k);
    for m = 1:min(nc5, k-1)
        sc = sc + C3(m+1) * a5(k-m);
    end
    y5(k) = sy + su + sc;
end

% Estimador Recursivo Estendido (com fator de esquecimento lambda < 1 para rastrear mudanca)
lambdas_5 = [1.0, 0.95, 0.90];
n_par5 = na5 + nb5 + nc5;
k0_5 = max([na5, nb5, nc5]) + 1;

b0_est_5 = zeros(length(lambdas_5), N5);

for idx_l = 1:length(lambdas_5)
    lam = lambdas_5(idx_l);
    P = 1000 * eye(n_par5);
    teta = zeros(n_par5, 1);
    w = zeros(N5, 1);

    for k = k0_5:N5
        fi = [-y5(k-1:-1:k-na5); u5(k:-1:k-nb5+1); w(k-1:-1:k-nc5)];
        erro = y5(k) - teta' * fi;
        K_g = (P * fi) / (lam + fi' * P * fi);
        teta = teta + K_g * erro;
        P = (P - K_g * fi' * P) / lam;

        % Residuo a posteriori (conforme MQRestendido.m)
        w(k) = y5(k) - teta' * fi;

        b0_est_5(idx_l, k) = teta(na5 + 2); % corresponde ao 2.o elemento de B3
    end
end

figure('Name', 'MQ Estendido Recursivo');
plot(1:N5, b0_est_5', 'LineWidth', 1.2); hold on;
plot(1:N5, b0_real_5, 'k--', 'LineWidth', 1.6);
title('MQ Estendido Recursivo: Convergencia de b_0 / b_0^*');
xlabel('Amostragem (k)'); ylabel('b_0');
leg5 = [arrayfun(@(l) sprintf('\\lambda = %.2f', l), lambdas_5, 'UniformOutput', false), {'Real'}];
legend(leg5, 'Location', 'best'); grid on;