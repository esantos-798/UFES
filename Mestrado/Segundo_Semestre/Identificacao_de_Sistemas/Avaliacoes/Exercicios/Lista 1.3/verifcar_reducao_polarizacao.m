%% Item 2.4 - Reducao da polarizacao via Monte Carlo (N_sim >= 100)
N_sim = 200; % >= 100 simulacoes conforme pedido
N = length(sbpa);
na = 3;
nb = 2;
nd = max(1, length(D2) - 1);
n_iter = 15;

u_in = sbpa(:);

% Armazenamento das estimativas: [a1, a2, a3, b0, b1]
th_mq_all  = zeros(N_sim, na + nb);
th_gmq_all = zeros(N_sim, na + nb);
d_gmq_all  = zeros(N_sim, nd);

% Criacao do modelo real (mesma estrutura do item 2.2)
model2 = poly2th([1], B2, [1], D2, A2, .1*ID);

for s = 1:N_sim
    % Novo ruido branco gaussiano a(k) com desvio padrao sqrt(0.1*ID) e media zero
    a_sim = sqrt(0.1 * ID) * randn(N, 1);
    
    % Simulacao da saida y2 com o ruido de modelagem
    y_sim = idsim([u_in, a_sim], model2);
    y_sim = y_sim(:);
    
    % 1. MQ padrao
    [th_mq, ~] = estima_mq_arx(y_sim, u_in, na, nb);
    th_mq_all(s, :) = th_mq';
    
    % 2. GMQ iterativo
    th_ab = th_mq;
    for it = 1:n_iter
        A_hat = [1, th_ab(1:na)'];
        B_hat = th_ab(na+1:end)';
        xi = zeros(N, 1);
        for k = (na+1):N
            xi(k) = y_sim(k) + A_hat(2:end) * y_sim(k-1:-1:k-na) - B_hat * u_in(k:-1:k-nb+1);
        end
        [th_d, ~] = estima_mq_ar(xi, nd);
        D_hat = [1, th_d'];
        
        yf = filter(D_hat, 1, y_sim);
        uf = filter(D_hat, 1, u_in);
        [th_ab, ~] = estima_mq_arx(yf, uf, na, nb);
    end
    th_gmq_all(s, :) = th_ab';
    d_gmq_all(s, :)  = th_d';
end

% Valores reais extraidos de A2 e B2 (ajuste se B2 tiver mais de 2 elementos)
real_params = [A2(2:na+1), B2(1:nb)];
real_d = D2(2:nd+1);

media_mq  = mean(th_mq_all, 1);
media_gmq = mean(th_gmq_all, 1);
media_d   = mean(d_gmq_all, 1);

disp('=== Comparacao: Real vs. Media MQ vs. Media GMQ ===');
disp('Parametros reais [a1 a2 a3 b0 b1]:'); disp(real_params);
disp('Media MQ padrao:                  '); disp(media_mq);
disp('Media GMQ iterativo:              '); disp(media_gmq);
disp('Parametro real D2(2:end):         '); disp(real_d);
disp('Media estimada D_hat(2:end):      '); disp(media_d);

% Histogramas comparativos (MQ vs GMQ) para os parametros principais
nomes_p = {'a_1', 'a_2', 'a_3', 'b_0', 'b_1'};
figure('Name', 'Histogramas MQ vs GMQ');
for j = 1:(na + nb)
    subplot(2, 3, j);
    histogram(th_mq_all(:, j), 20, 'Normalization', 'pdf');
    hold on;
    histogram(th_gmq_all(:, j), 20, 'Normalization', 'pdf');
    xline(real_params(j), 'k--', 'LineWidth', 1.8);
    xline(media_gmq(j), 'r-', 'LineWidth', 1.5);
    title(['Parametro ', nomes_p{j}]);
    xlabel('Valor estimado');
    ylabel('Densidade');
    if j == 1
        legend('MQ Padrao', 'GMQ', 'Real', 'Media GMQ', 'Location', 'best');
    end
    grid on;
end

% Histograma do parametro do filtro AR de ruido
% Ajuste de sinal para comparar diretamente com D2(2)
d_est_pol = -d_gmq_all(:, 1);
media_d_pol = mean(d_est_pol);

figure('Name', 'Histograma Filtro de Ruido D (convencao D2)');
histogram(d_est_pol, 20, 'Normalization', 'pdf');
hold on;
xline(real_d(1), 'k--', 'LineWidth', 1.8);
xline(media_d_pol, 'r-', 'LineWidth', 1.5);
title('Coeficiente d_1 (convencao D_2)');
xlabel('Valor estimado');
ylabel('Densidade');
legend('GMQ', 'Real (D_2)', 'Media GMQ', 'Location', 'best');
grid on;

%% Funcoes locais de apoio (devem ficar no final do arquivo .m)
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