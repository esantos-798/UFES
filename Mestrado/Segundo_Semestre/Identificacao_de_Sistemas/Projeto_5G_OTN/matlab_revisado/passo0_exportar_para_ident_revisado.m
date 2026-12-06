%% PASSO 0 (revisado, protocolo) - Modelo = mediana de 20 calibracoes (sementes 5000-5019)
% Entradas: dados_cal_Ts{20,100}ms_s{5000..5019}.csv  (exportar_calibracoes_protocolo.py)
% Saidas:   modelo_protocolo_MATLAB_Ts{20,100}ms.mat   (a1, b1, b2, s2m, um_m, ym_m, ord)
%           dados_ident_Ts{20,100}ms.mat               (ze, zv: semente 5000, para o Ident)

clear; clc;
SEEDS  = 5000:5019;
config = struct('ts', {20, 100}, 'ord', {[1 2 0], [1 1 0]});

for c = 1:numel(config)
    ts_ms = config(c).ts;
    ord   = config(c).ord;
    nb    = ord(2);
    Ts    = ts_ms / 1000;

    TH = zeros(numel(SEEDS), 3);
    S2 = zeros(numel(SEEDS), 1);
    UM = zeros(numel(SEEDS), 1);
    YM = zeros(numel(SEEDS), 1);

    for i = 1:numel(SEEDS)
        T  = readtable(sprintf('dados_cal_Ts%dms_s%d.csv', ts_ms, SEEDS(i)));
        t  = T.tempo_s;
        u  = T.trafego_u;
        y  = T.atraso_y;
        ie = t <= 60;                                   % janela de estimacao (protocolo)
        um = mean(u(ie));
        ym = mean(y(ie));
        uc = u(ie) - um;
        yc = y(ie) - ym;
        N  = numel(yc);

        % Alvo y(k) para k = 3..N (1-based). Regressores: -y(k-1), u(k), u(k-1)
        Yv = yc(3:N);
        if nb == 1
            Psi = [-yc(2:N-1), uc(3:N)];
        else
            Psi = [-yc(2:N-1), uc(3:N), uc(2:N-1)];
        end
        th = Psi \ Yv;
        s2 = mean((Yv - Psi * th).^2);                  % mesma definicao do script Python
        if nb == 1
            th = [th(1); th(2); 0];                     % b2 = 0 para ARX(1,1,0)
        end
        TH(i, :) = th(:)';
        S2(i) = s2;
        UM(i) = um;
        YM(i) = ym;
    end

    a1   = median(TH(:, 1));
    b1   = median(TH(:, 2));
    b2   = median(TH(:, 3));
    s2m  = median(S2);
    um_m = median(UM);
    ym_m = median(YM);
    save(sprintf('modelo_protocolo_MATLAB_Ts%dms.mat', ts_ms), ...
         'a1', 'b1', 'b2', 's2m', 'um_m', 'ym_m', 'ord');
    fprintf('Ts=%3d ms  ARX%s: mediana a1=%+.4f  b=(%.4f, %.4f)  s2=%.3e  dp(a1)=%.4f\n', ...
            ts_ms, mat2str(ord), a1, b1, b2, s2m, std(TH(:, 1)));

    % Semente 5000 para inspecao no Ident (estimacao 0-60 s; validacao 60-200 s)
    T  = readtable(sprintf('dados_cal_Ts%dms_s5000.csv', ts_ms));
    t  = T.tempo_s;
    u  = T.trafego_u;
    y  = T.atraso_y;
    ie = t <= 60;
    iv = t > 60;
    ze = iddata(y(ie) - mean(y(ie)), u(ie) - mean(u(ie)), Ts);
    zv = iddata(y(iv) - mean(y(ie)), u(iv) - mean(u(ie)), Ts);
    save(sprintf('dados_ident_Ts%dms.mat', ts_ms), 'ze', 'zv', 'Ts');
end
fprintf('[OK] Passo 0 revisado concluido.\n');