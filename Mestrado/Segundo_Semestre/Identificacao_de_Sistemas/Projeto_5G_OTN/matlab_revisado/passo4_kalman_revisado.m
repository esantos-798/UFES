%% PASSO 4 (revisado, protocolo) - Kalman (4 casos) e CUSUM com reset, h = 155
% Modelo: mediana das calibracoes (passo0). Indexacao: x(k+1) usa u(k+1) e u(k) (nk = 0).
% Parte A: cobertura e RMSE na validacao saudavel (semente 5000, 60-200 s). Tabela 5 do artigo.
% Parte B: deteccao na semente de falha 9000 (10->9 Gbps em t = 150 s). Figura 7.
% Entradas: dados_cal_Ts20ms_s5000.csv e dados_falha_Ts20ms_s9000.csv (exportar_calibracoes_protocolo.py)

clear; clc; close all;
M  = load('modelo_protocolo_MATLAB_Ts20ms.mat');
a1 = M.a1;  b1 = M.b1;  b2 = M.b2;  s2 = M.s2m;  um = M.um_m;  ym = M.ym_m;
Ad = -a1;
R_SENS = 0.01^2;
KREF   = 0.5;
H_OP   = 155;
T_FALHA = 150;

casos = {  % nome  Q        R
    'a', 0.01*s2, 0.01*s2;
    'b', 0.01*s2, 1.00*s2;
    'c', 1.00*s2, 0.01*s2;
    'd', s2,      R_SENS;
};

%% ---- Parte A: validacao saudavel (semente 5000)
T   = readtable('dados_cal_Ts20ms_s5000.csv');
t   = T.tempo_s;
uc  = T.trafego_u - um;
yc  = T.atraso_y - ym;
yr  = T.ref_atraso_sem_ruido - ym;
jan = (t >= 60) & (t <= 200);

fprintf('\nParte A - cobertura 2 sigma e RMSE (semente 5000, 60-200 s, modelo mediano)\n');
fprintf('caso | RMSE [ms] | K medio | cobertura\n');
for c = 1:size(casos, 1)
    [xf, Pp, ~, ~, Kk] = kalman_run(yc, uc, Ad, b1, b2, casos{c, 2}, casos{c, 3});
    rmse = sqrt(mean((xf(jan) - yr(jan)).^2));
    cob  = 100 * mean(abs(yr(jan) - xf(jan)) <= 2 * sqrt(Pp(jan)));
    fprintf('  %s  | %9.5f | %7.3f | %7.1f%%\n', casos{c, 1}, rmse, mean(Kk(jan)), cob);
end

%% ---- Parte B: deteccao na semente de falha 9000, caso d, CUSUM com reset
F    = readtable('dados_falha_Ts20ms_s9000.csv');
tf   = F.tempo_s;
uf   = F.trafego_u - um;
yf_m = F.atraso_y - ym;
yr_f = F.ref_atraso_sem_ruido - ym;
[xf_d, ~, nu_d, S_d, ~] = kalman_run(yf_m, uf, Ad, b1, b2, casos{4, 2}, casos{4, 3});

N = numel(tf);
g = 0;
g_hist = zeros(N, 1);
alarme = false(N, 1);
for k = 2:N
    z = nu_d(k) / sqrt(S_d(k));
    g = max(0, g + z - KREF);
    g_hist(k) = g;
    if g > H_OP
        alarme(k) = true;
        g = 0;
    end
end
idx = find(alarme & tf >= T_FALHA, 1, 'first');
if isempty(idx)
    t_al = NaN;
else
    t_al = tf(idx);
end
fprintf('\nParte B - semente 9000: primeiro alarme apos a falha t = %.2f s (latencia %.2f s)\n', ...
        t_al, t_al - T_FALHA);
fprintf('Alarmes antes da falha (t < 150 s): %d\n', sum(alarme & tf < T_FALHA));

fig = figure('Name', 'Figura 7 (MATLAB, revisada)', 'Position', [100 100 1000 720]);
sel = (tf >= 135) & (tf <= 175);
subplot(2, 1, 1);
plot(tf(sel), yr_f(sel) + ym, 'b', 'LineWidth', 1.2); hold on;
plot(tf(sel), yf_m(sel) + ym, 'g:', 'LineWidth', 0.9);
plot(tf(sel), xf_d(sel) + ym, 'r', 'LineWidth', 1.1);
xline(T_FALHA, 'k--', 'LineWidth', 1.2);
legend({'y real', 'y medido', 'y filtrado (Kalman)'}, 'Location', 'best');
title('Zoom em torno da falha (135-175 s)'); xlabel('Tempo (s)'); ylabel('Atraso (ms)'); grid on;
subplot(2, 1, 2);
plot(tf, g_hist, 'r', 'LineWidth', 1.1); hold on;
yline(H_OP, 'k--', sprintf('Limiar h = %d', H_OP), 'LineWidth', 1.2);
xline(T_FALHA, 'b--', 'Falha t = 150 s', 'LineWidth', 1.2);
if ~isnan(t_al)
    xline(t_al, 'm:', sprintf('Alarme t = %.2f s', t_al), 'LineWidth', 1.2);
end
title('Detector CUSUM com reset sobre a inovacao do Filtro de Kalman');
xlabel('Tempo (s)'); ylabel('Estatistica g_k'); grid on;
saveas(fig, 'fig_passo4_kalman_deteccao_cusum_h155_matlab.png');

fprintf('\n[OK] Passo 4 revisado concluido.\n');

%% ================= Funcao local =================
function [xf, Pp, nu, S, K] = kalman_run(yc, uc, Ad, b1, b2, Q, R)
% Kalman escalar do ARX(1,2,0), H = 1, T = 1.
% x(k+1) = Ad x(k) + b1 u(k+1) + b2 u(k) + w(k);  y(k) = x(k) + v(k)
N  = numel(yc);
xf = zeros(N, 1);  Pp = zeros(N, 1);  nu = zeros(N, 1);
S  = zeros(N, 1);  K  = zeros(N, 1);
x = yc(1);  P = R;
xf(1) = x;  Pp(1) = P;
for k = 1:N-1
    xm = Ad * x + b1 * uc(k+1) + b2 * uc(k);      % previsao (eq. 10.b)
    Pm = Ad * P * Ad + Q;                          % eq. 10.c
    s  = Pm + R;                                   % eq. 8
    kk = Pm / s;                                   % eq. 11
    nu(k+1) = yc(k+1) - xm;                        % inovacao (eq. 10.a)
    x  = xm + kk * nu(k+1);                        % eq. 12
    P  = Pm - kk * Pm;                             % eq. 15
    xf(k+1) = x;  Pp(k+1) = P;
    S(k+1)  = s;  K(k+1)  = kk;
end
end