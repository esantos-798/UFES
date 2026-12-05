%% ========================================================================
%  ITEM 3.3 - MQ Recursivo com Variavel Instrumental (VIR)
%  Baseado em MQRinstrumental.m e Aguirre (3a ed., Secao 7.3)
%  ========================================================================
% Nota metodologica (para comentario no relatorio):
% Na tentativa inicial com modelo auxiliar realimentado (y_aux), o produto
% interno fi'*P*zeta no denominador do ganho K_vi sofreu cancelamento
% transitorio por volta de k = 41, gerando um pico numerico espurio (~700).
% Seguindo a estrutura de MQRinstrumental.m e Aguirre (Secao 7.3), adotam-se
% entradas atrasadas u(k-i) como instrumentos zeta(k): por serem exogenas
% (sinal SBPA), sao descorrelacionadas do ruido colorido e(k) e fortemente
% correlacionadas com a dinamica da planta, garantindo estabilidade numerica.

lam_vi = 0.96; % fator de esquecimento para acompanhar mudancas em k=200 e k=300
theta_vi = zeros(n_par, 1);
P_vi = 1e4 * eye(n_par);
hist_33 = zeros(N, n_par);

for k = 5:N
    % Vetor de regressores (contem saidas ruidosas y(k-1..k-3))
    phi = [-y_color(k-1); -y_color(k-2); -y_color(k-3); u(k); u(k-1)];

    % Vetor de variaveis instrumentais zeta(k) usando entradas atrasadas
    % (dimensao 5x1, analogo ao MQRinstrumental.m adaptado para 3a ordem e nk=0)
    zeta = [u(k); u(k-1); u(k-2); u(k-3); u(k-4)];

    % Erro de predicao a priori
    err = y_color(k) - phi' * theta_vi;

    % Ganho instrumental e atualizacao recursiva (Aguirre, Secao 7.3)
    denom = lam_vi + phi' * P_vi * zeta;
    K_vi = (P_vi * zeta) / denom;
    theta_vi = theta_vi + K_vi * err;
    P_vi = (P_vi - K_vi * phi' * P_vi) / lam_vi;

    hist_33(k, :) = theta_vi';
end

figure('Name', 'Item 3.3 - Variavel Instrumental Recursiva (VIR)');
subplot(2,1,1); hold on; grid on;
plot(1:N, hist_33(:, 1), 'b', 'LineWidth', 1.3, 'DisplayName', 'a_1 estimado (VIR)');
plot([1 199 200 N], [a1_ini a1_ini a1_star a1_star], '--r', 'LineWidth', 1.5, 'DisplayName', 'a_1 / a_1^* Real');
ylim([-0.2 1.2]);
title('Convergencia de a_1 / a_1^* via VIR (\lambda = 0.96)');
xlabel('Amostra k'); ylabel('a_1'); legend('Location', 'best');

subplot(2,1,2); hold on; grid on;
plot(1:N, hist_33(:, 4), 'b', 'LineWidth', 1.3, 'DisplayName', 'b_0 estimado (VIR)');
plot([1 299 300 N], [b0_ini b0_ini b0_star b0_star], '--r', 'LineWidth', 1.5, 'DisplayName', 'b_0 / b_0^* Real');
ylim([0.4 2.0]);
title('Convergencia de b_0 / b_0^* via VIR (\lambda = 0.96)');
xlabel('Amostra k'); ylabel('b_0'); legend('Location', 'best');