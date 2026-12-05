ID = 5;
N_sim = 100; % mínimo de 100 estimativas
na = 3; nb = 2; nk = 0;

% Cria o modelo real OE: y = (B2/A2)*u + (1/D2)*a
model2 = poly2th([1], B2, [1], D2, A2, 0.1*ID);

A_est = zeros(N_sim, na + 1);
B_est = zeros(N_sim, nb);

for i = 1:N_sim
    a_mc = sqrt(0.1 * ID) * randn(x2, 1);
    y2 = idsim([sbpa' a_mc], model2);
    z2 = [sbpa' y2];

    SYS2 = arx(z2, [na nb nk]);
    [Ae, Be] = th2poly(SYS2);

    A_est(i, :) = Ae;
    B_est(i, :) = Be;
end

% Comparação entre valores reais e médias estimadas
disp('A2 real vs Média MQ:');
disp([A2; mean(A_est)]);

disp('B2 real:');
disp(B2);
disp('Média MQ (B_est):');
disp(mean(B_est));

% Histogramas dos parâmetros estimados (exemplo para a1, a2, a3 e b0, b1)
figure;
for j = 1:na
    subplot(2, 3, j);
    histogram(A_est(:, j+1), 15);
    hold on;
    xline(A2(j+1), 'r--', 'LineWidth', 2);
    title(['Parâmetro a_', num2str(j)]);
    legend('Estimativas MQ', 'Valor Real');
end

n_b_plot = min(length(B2), size(B_est, 2));
for j = 1:n_b_plot
    subplot(2, 3, 3 + j);
    histogram(B_est(:, j), 15);
    hold on;
    xline(B2(j), 'r--', 'LineWidth', 2);
    title(['Parâmetro b_', num2str(j)]);
    legend('Estimativas MQ', 'Valor Real');
end