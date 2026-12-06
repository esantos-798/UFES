% Importacao rapida dos dados da planta (semente 5000) para o Workspace e Ident
% Altere cenario_ms para 20 (caso principal) ou 100 (contraste).
clear; clc;

cenario_ms = 20;  % 20 ou 100

if cenario_ms == 20
    arq = 'dados_calibracao_Ts20ms.csv';
    Ts  = 0.02;
    ord = [1 2 0];  % ARX(1,2,0) conforme PROTOCOLO_FINAL.md
else
    arq = 'dados_calibracao_Ts100ms.csv';
    Ts  = 0.10;
    ord = [1 1 0];  % ARX(1,1,0) conforme PROTOCOLO_FINAL.md
end

T = readtable(arq);

% Janela de calibracao (0-60 s) e validacao saudavel (60-200 s)
idx_est = T.tempo_s <= 60;
idx_val = T.tempo_s > 60;

u_m = mean(T.trafego_u(idx_est));
y_m = mean(T.atraso_y(idx_est));

ze = iddata(T.atraso_y(idx_est) - y_m, T.trafego_u(idx_est) - u_m, Ts, ...
    'InputName', 'Trafego u (Gbps)', 'OutputName', 'Atraso y (ms)');
zv = iddata(T.atraso_y(idx_val) - y_m, T.trafego_u(idx_val) - u_m, Ts, ...
    'InputName', 'Trafego u (Gbps)', 'OutputName', 'Atraso y (ms)');
dados_brutos = iddata(T.atraso_y, T.trafego_u, Ts);

m = arx(ze, ord);
th = m.Report.Parameters.ParVector;
fprintf('Cenario Ts = %d ms | Modelo ARX(%d,%d,%d)\n', cenario_ms, ord(1), ord(2), ord(3));
disp('Parametros [a1 b1 ...]:');
disp(th');

% Para abrir no Ident: digite 'ident' e importe 'ze' (Working Data) e 'zv' (Validation Data)
% via Import data -> Data object. Atencao: ao estimar no Ident, ajuste Delays (nk) = 0!
