%% PASSO 0 - Exportar dados da planta fluida (Python -> MATLAB / Toolbox Ident)
% Gera arquivos .mat prontos para o System Identification Toolbox ('ident')
% e para os scripts equivalentes a Lista 2 (Passos 1 a 4).
%
% Arquivos lidos da pasta pai (Projeto_5G_OTN):
%   - dados_calibracao_Ts20ms.csv  / dados_calibracao_Ts100ms.csv  (semente 5000, saudavel 0-200 s)
%   - dados_simulacao_Ts20ms.csv   / dados_simulacao_Ts100ms.csv   (semente 42, falha t=150 s)
%
% Saidas geradas na pasta matlab/:
%   - dados_ident_Ts20ms.mat   (objetos iddata ze_20ms, zv_20ms, dados_20ms + vetores)
%   - dados_ident_Ts100ms.mat  (objetos iddata ze_100ms, zv_100ms, dados_100ms + vetores)
%   - dados_ident_5g_otn.mat   (tudo consolidado para os Passos 1 a 4)

clear; clc;
raiz = fileparts(pwd);
if ~exist(fullfile(raiz, 'dados_calibracao_Ts20ms.csv'), 'file')
    raiz = pwd;
end

cenarios = [20, 100];
tudo = struct();

for c = 1:length(cenarios)
    ts_ms = cenarios(c);
    Ts = ts_ms / 1000;
    suf = sprintf('Ts%dms', ts_ms);

    % 1. Dados de calibracao (saudaveis, 0-200 s)
    T_cal = readtable(fullfile(raiz, sprintf('dados_calibracao_%s.csv', suf)));
    t = T_cal.tempo_s;
    u = T_cal.trafego_u;
    y = T_cal.atraso_y;

    % Divisao do protocolo: 0-60 s (Estimacao) e 60-200 s (Validacao)
    idx_e = (t <= 60.0);
    idx_v = (t > 60.0);

    u_media = mean(u(idx_e));
    y_media = mean(y(idx_e));

    dados = iddata(y, u, Ts, 'Tstart', t(1), ...
        'InputName', 'Trafego u', 'InputUnit', 'Gbps', ...
        'OutputName', 'Atraso y', 'OutputUnit', 'ms');

    ze = iddata(y(idx_e) - y_media, u(idx_e) - u_media, Ts, 'Tstart', t(find(idx_e,1)), ...
        'InputName', 'Trafego u (centrado)', 'InputUnit', 'Gbps', ...
        'OutputName', 'Atraso y (centrado)', 'OutputUnit', 'ms');

    zv = iddata(y(idx_v) - y_media, u(idx_v) - u_media, Ts, 'Tstart', t(find(idx_v,1)), ...
        'InputName', 'Trafego u (centrado)', 'InputUnit', 'Gbps', ...
        'OutputName', 'Atraso y (centrado)', 'OutputUnit', 'ms');

    % 2. Dados completos com falha em t = 150 s (0-300 s)
    T_sim = readtable(fullfile(raiz, sprintf('dados_simulacao_%s.csv', suf)));
    t_sim = T_sim.tempo_s;
    u_sim = T_sim.trafego_u;
    y_sim = T_sim.atraso_y;
    C_sim = T_sim.ref_capacidade_C;
    y_real_sim = T_sim.ref_atraso_sem_ruido;

    % Salva .mat individual por cenario (nomes genericos ze, zv, dados, u, y, Ts para facilitar o ident)
    if ts_ms == 20
        dados_20ms = dados; ze_20ms = ze; zv_20ms = zv;
        u_20ms = u; y_20ms = y; t_20ms = t; Ts_20ms = Ts;
        u_media_20ms = u_media; y_media_20ms = y_media;
        t_sim_20ms = t_sim; u_sim_20ms = u_sim; y_sim_20ms = y_sim;
        C_sim_20ms = C_sim; y_real_sim_20ms = y_real_sim;
        save('dados_ident_Ts20ms.mat', 'dados', 'ze', 'zv', 'u', 'y', 't', 'Ts', ...
            'u_media', 'y_media', 'dados_20ms', 'ze_20ms', 'zv_20ms', ...
            't_sim', 'u_sim', 'y_sim', 'C_sim', 'y_real_sim');
    else
        dados_100ms = dados; ze_100ms = ze; zv_100ms = zv;
        u_100ms = u; y_100ms = y; t_100ms = t; Ts_100ms = Ts;
        u_media_100ms = u_media; y_media_100ms = y_media;
        t_sim_100ms = t_sim; u_sim_100ms = u_sim; y_sim_100ms = y_sim;
        C_sim_100ms = C_sim; y_real_sim_100ms = y_real_sim;
        save('dados_ident_Ts100ms.mat', 'dados', 'ze', 'zv', 'u', 'y', 't', 'Ts', ...
            'u_media', 'y_media', 'dados_100ms', 'ze_100ms', 'zv_100ms', ...
            't_sim', 'u_sim', 'y_sim', 'C_sim', 'y_real_sim');
    end

    fprintf('[OK] Ts = %3d ms | N_est = %4d (0-60s) | N_val = %4d (60-200s) | u_med=%.3f Gbps | y_med=%.4f ms\n', ...
        ts_ms, sum(idx_e), sum(idx_v), u_media, y_media);
end

save('dados_ident_5g_otn.mat', ...
    'dados_20ms', 'ze_20ms', 'zv_20ms', 'u_20ms', 'y_20ms', 't_20ms', 'Ts_20ms', 'u_media_20ms', 'y_media_20ms', ...
    't_sim_20ms', 'u_sim_20ms', 'y_sim_20ms', 'C_sim_20ms', 'y_real_sim_20ms', ...
    'dados_100ms', 'ze_100ms', 'zv_100ms', 'u_100ms', 'y_100ms', 't_100ms', 'Ts_100ms', 'u_media_100ms', 'y_media_100ms', ...
    't_sim_100ms', 'u_sim_100ms', 'y_sim_100ms', 'C_sim_100ms', 'y_real_sim_100ms');

fprintf('[OK] Arquivo consolidado salvo: dados_ident_5g_otn.mat\n');
fprintf('\n--- COMO ABRIR NO IDENT (conforme Interface-grafica-ident.pdf) ---\n');
fprintf('1. load(''dados_ident_Ts20ms.mat'')  (ou dados_ident_Ts100ms.mat)\n');
fprintf('2. ident\n');
fprintf('3. Import data -> Data object -> importe ''ze'' e ''zv'' (ou Time-domain signals com u, y e Ts)\n');
fprintf('4. Arraste ''ze'' para Working Data e ''zv'' para Validation Data\n');
fprintf('5. Estimate -> Linear Parametric Models -> IMPORTANTE: defina Delays (nk) = 0!\n');
