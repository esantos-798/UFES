%% PASSO 1 - Identificacao parametrica (equivalente a Questao 1 da Lista 2)
% Compara ARX, ARMAX, OE e BJ (ordens <= 3) para Ts = 20 ms e Ts = 100 ms,
% calcula FIT (compare do Ident e metrica MAE da Lista 2), AIC, FPE,
% extrai polinomios [A, B, C, D, F] via polydata, e gera graficos de
% comparacao e analise de residuos.

clear; clc; close all;
if ~exist('dados_ident_5g_otn.mat', 'file')
    passo0_exportar_para_ident;
end
load('dados_ident_5g_otn.mat');

cenarios = {
    'Ts20ms',  20,  ze_20ms,  zv_20ms,  [1 2 0];
    'Ts100ms', 100, ze_100ms, zv_100ms, [1 1 0];
};

for c = 1:size(cenarios, 1)
    nome_cen = cenarios{c, 1};
    ts_ms    = cenarios{c, 2};
    ze       = cenarios{c, 3};
    zv       = cenarios{c, 4};
    ord_ref  = cenarios{c, 5};

    fprintf('\n=====================================================================\n');
    fprintf('CENARIO %s (Ts = %d ms) | Est: 0-60s (%d am.) | Val: 60-200s (%d am.)\n', ...
        nome_cen, ts_ms, length(ze.y), length(zv.y));
    fprintf('=====================================================================\n');

    % Estruturas testadas (ordens <= 3, conforme Lista 2, com nk=0 e contraste nk=1)
    lista = {
        'ARX(1,1,1) [nk=1!]', 'ARX',   [1 1 1];
        'ARX(1,1,0)',         'ARX',   [1 1 0];
        'ARX(1,2,0)',         'ARX',   [1 2 0];
        'ARX(2,2,0)',         'ARX',   [2 2 0];
        'ARX(3,3,0)',         'ARX',   [3 3 0];
        'ARMAX(1,1,1,0)',     'ARMAX', [1 1 1 0];
        'ARMAX(1,2,1,0)',     'ARMAX', [1 2 1 0];
        'ARMAX(2,2,1,0)',     'ARMAX', [2 2 1 0];
        'OE(1,1,0)',          'OE',    [1 1 0];
        'OE(2,1,0)',          'OE',    [2 1 0];
        'BJ(1,1,1,1,0)',      'BJ',    [1 1 1 1 0];
        'BJ(2,1,1,1,0)',      'BJ',    [2 1 1 1 0];
    };

    n_mod = size(lista, 1);
    Modelo    = strings(n_mod, 1);
    Estrutura = strings(n_mod, 1);
    Ordens    = strings(n_mod, 1);
    FIT_sim   = zeros(n_mod, 1);
    FIT_1step = zeros(n_mod, 1);
    FIT_L2    = zeros(n_mod, 1);
    AIC_val   = zeros(n_mod, 1);
    FPE_val   = zeros(n_mod, 1);
    AC1_res   = zeros(n_mod, 1);
    modelos_fit = cell(n_mod, 1);

    opt_oe = oeOptions('Display', 'off');
    opt_bj = bjOptions('Display', 'off');
    opt_ax = armaxOptions('Display', 'off');

    for i = 1:n_mod
        nome_m = lista{i, 1};
        tipo   = lista{i, 2};
        ord    = lista{i, 3};

        switch tipo
            case 'ARX',   sys = arx(ze, ord);
            case 'ARMAX', sys = armax(ze, ord, opt_ax);
            case 'OE',    sys = oe(ze, ord, opt_oe);
            case 'BJ',    sys = bj(ze, ord, opt_bj);
        end
        modelos_fit{i} = sys;

        [~, f_sim, ~] = compare(zv, sys);
        [~, f_1, ~]   = compare(zv, sys, 1);
        yp = predict(sys, zv, 1);
        f_l2 = (1 - sum(abs(zv.y - yp.y)) / sum(abs(zv.y))) * 100;

        r = resid(zv, sys);
        e = r.y;
        ac1 = sum(e(2:end) .* e(1:end-1)) / sum(e.^2);

        Modelo(i)    = string(nome_m);
        Estrutura(i) = string(tipo);
        Ordens(i)    = string(mat2str(ord));
        FIT_sim(i)   = f_sim;
        FIT_1step(i) = f_1;
        FIT_L2(i)    = f_l2;
        AIC_val(i)   = aic(sys);
        FPE_val(i)   = fpe(sys);
        AC1_res(i)   = ac1;
    end

    T_tab = table(Modelo, Estrutura, Ordens, FIT_sim, FIT_1step, FIT_L2, AIC_val, FPE_val, AC1_res);
    disp(T_tab);
    writetable(T_tab, sprintf('tabela_modelos_ident_%s.csv', nome_cen));

    % Polinomios do modelo ARX de referencia do protocolo (polydata = substituto moderno de th2poly)
    sys_ref = arx(ze, ord_ref);
    [A, B, C, D, F] = polydata(sys_ref);
    LAM = sys_ref.NoiseVariance;
    fprintf('--- Polinomios do modelo de referencia ARX%s (equivalente a th2poly) ---\n', mat2str(ord_ref));
    fprintf('A = %s\n', mat2str(A, 5));
    fprintf('B = %s\n', mat2str(B, 5));
    fprintf('C = %s | D = %s | F = %s | NoiseVariance = %.6f\n', ...
        mat2str(C, 5), mat2str(D, 5), mat2str(F, 5), LAM);

    % Compara tambem ARMAX(1,2,1,0) para exibir C(q)
    idx_armax = find(strcmp(Modelo, 'ARMAX(1,2,1,0)'));
    [Aa, Ba, Ca] = polydata(modelos_fit{idx_armax});
    LAMa = modelos_fit{idx_armax}.NoiseVariance;
    fprintf('--- Polinomios ARMAX(1,2,1,0) ---\n');
    fprintf('A = %s | B = %s | C = %s | NoiseVariance = %.6f\n', ...
        mat2str(Aa, 5), mat2str(Ba, 5), mat2str(Ca, 5), LAMa);

    % Grafico 1: Saida na validacao (primeiros 10 s de zv)
    sys_armax = modelos_fit{idx_armax};
    sys_oe    = modelos_fit{find(strcmp(Modelo, 'OE(1,1,0)'))};
    sys_bj    = modelos_fit{find(strcmp(Modelo, 'BJ(1,1,1,1,0)'))};

    [y_arx, f1]   = compare(zv, sys_ref, 1);
    [y_armax, f2] = compare(zv, sys_armax, 1);
    [y_bj, f3]    = compare(zv, sys_bj, 1);

    fig1 = figure('Name', sprintf('Passo 1 - Validacao %s', nome_cen), 'Position', [100 100 950 500]);
    tv = zv.SamplingInstants;
    sel = tv <= (tv(1) + 10.0);
    plot(tv(sel), zv.y(sel), 'k', 'LineWidth', 1.2); hold on;
    plot(tv(sel), y_arx.y(sel), 'b--', 'LineWidth', 1.1);
    plot(tv(sel), y_armax.y(sel), 'r-.', 'LineWidth', 1.1);
    plot(tv(sel), y_bj.y(sel), 'g:', 'LineWidth', 1.3);
    grid on;
    xlabel('Tempo (s)'); ylabel('Atraso centrado y (ms)');
    title(sprintf('Comparacao na Validacao (60-70 s) - %s', nome_cen));
    legend({'Real (zv)', ...
        sprintf('ARX%s (FIT=%.1f%%)', mat2str(ord_ref), f1), ...
        sprintf('ARMAX(1,2,1,0) (FIT=%.1f%%)', f2), ...
        sprintf('BJ(1,1,1,1,0) (FIT=%.1f%%)', f3)}, 'Location', 'best');
    saveas(fig1, sprintf('fig_passo1_comparacao_%s.png', nome_cen));

    % Grafico 2: Analise de residuos (autocorrelacao e correlacao cruzada como no Ident)
    fig2 = figure('Name', sprintf('Passo 1 - Residuos %s', nome_cen), 'Position', [120 120 900 500]);
    resid(zv, sys_ref);
    title(sprintf('Analise de Residuos (ARX%s) - %s', mat2str(ord_ref), nome_cen));
    saveas(fig2, sprintf('fig_passo1_residuos_%s.png', nome_cen));
end
fprintf('\n[OK] Passo 1 concluido. Tabelas CSV e figuras PNG salvas na pasta matlab/.\n');
