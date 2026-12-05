%% Questao 3.4 - MQR Generalizado (GMQ Recursivo)
% Reutiliza y_real, u_vec, a1_real_hist, b0_real_hist e lambdas gerados no item 3.3

nd = max(1, length(D2) - 1);
a1_gmq_rec = zeros(length(lambdas), N);
b0_gmq_rec = zeros(length(lambdas), N);

for idx_l = 1:length(lambdas)
    lam = lambdas(idx_l);

    % Estimador principal (A e B)
    P_ab = 1000 * eye(6, 6);
    teta_ab = zeros(6, 1);

    % Estimador auxiliar do filtro de ruido D(q)
    P_d = 1000 * eye(nd, nd);
    teta_d = zeros(nd, 1);

    xi_hist = zeros(N, 1);
    yf_hist = zeros(N, 1);
    uf_hist = zeros(N, 1);

    for k = 6:N
        % 1. Erro de equacao bruto e atualizacao recursiva de D(q)
        fi_bruto = [-y_real(k-1); -y_real(k-2); -y_real(k-3); u_vec(k); u_vec(k-1); u_vec(k-2)];
        xi_hist(k) = y_real(k) - teta_ab' * fi_bruto;

        fi_d = -xi_hist(k-1:-1:k-nd);
        err_d = xi_hist(k) - teta_d' * fi_d;
        K_d = (P_d * fi_d) / (lam + fi_d' * P_d * fi_d);
        teta_d = teta_d + K_d * err_d;
        P_d = (P_d - K_d * fi_d' * P_d) / lam;

        D_curr = [1; teta_d];

        % 2. Filtragem online de y e u por D_hat(q)
        yf_hist(k) = D_curr' * y_real(k:-1:k-nd);
        uf_hist(k) = D_curr' * u_vec(k:-1:k-nd);

        % 3. Atualizacao recursiva de (A, B) nos sinais filtrados
        fi_f = [-yf_hist(k-1); -yf_hist(k-2); -yf_hist(k-3); uf_hist(k); uf_hist(k-1); uf_hist(k-2)];
        err_ab = yf_hist(k) - teta_ab' * fi_f;
        K_ab = (P_ab * fi_f) / (lam + fi_f' * P_ab * fi_f);
        teta_ab = teta_ab + K_ab * err_ab;
        P_ab = (P_ab - K_ab * fi_f' * P_ab) / lam;

        a1_gmq_rec(idx_l, k) = teta_ab(1);
        b0_gmq_rec(idx_l, k) = teta_ab(5);
    end
end

figure('Name', 'Questao 3.4 - GMQ Recursivo');
subplot(2, 1, 1);
plot(1:N, a1_gmq_rec', 'LineWidth', 1.1); hold on;
plot(1:N, a1_real_hist, 'k--', 'LineWidth', 1.6);
title('GMQ Recursivo: a_1 / a_1^*');
xlabel('Amostragem (k)'); ylabel('a_1');
legend(leg_str, 'Location', 'best'); grid on;

subplot(2, 1, 2);
plot(1:N, b0_gmq_rec', 'LineWidth', 1.1); hold on;
plot(1:N, b0_real_hist, 'k--', 'LineWidth', 1.6);
title('GMQ Recursivo: b_0 / b_0^*');
xlabel('Amostragem (k)'); ylabel('b_0');
legend(leg_str, 'Location', 'best'); grid on;