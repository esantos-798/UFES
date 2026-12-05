%% Item 2.5 - Estimacao do filtro D via Equacoes de Yule-Walker
% Usando o residuo xi estimado no item 2.3 (e comparando com o ruido e do item 2.1)

nd = max(1, length(D2) - 1);

% 1. A partir do residuo xi do modelo (cenario pratico sem acesso direto a e(k))
r_xi = xcorr(xi, nd, 'biased'); % lags de -nd a +nd
% Em xcorr(x, maxlag), o lag 0 esta no indice maxlag + 1
zero_idx = nd + 1;
gamma_xi = r_xi(zero_idx:end); % [gamma(0), gamma(1), ..., gamma(nd)]

% Matriz de Toeplitz com gamma(0..nd-1)
R_yw = toeplitz(gamma_xi(1:nd));
rhs_yw = -gamma_xi(2:nd+1); % sinal conforme 1 + d1*q^-1 + ... = 0

d_yw_xi = R_yw \ rhs_yw;
D_yw_xi = [1, d_yw_xi'];

% 2. Teste de referencia usando o sinal de ruido e(k) simulado no item 2.1
if exist('e', 'var')
    r_e = xcorr(e, nd, 'biased');
    gamma_e = r_e(nd+1:end);
    R_yw_e = toeplitz(gamma_e(1:nd));
    rhs_yw_e = -gamma_e(2:nd+1);
    d_yw_e = R_yw_e \ rhs_yw_e;
    D_yw_e = [1, d_yw_e'];
    disp('D estimado por Yule-Walker (sobre e simulado): '); disp(D_yw_e);
end

disp('D2 fornecido por polifun2:                       '); disp(D2);
disp('D estimado por Yule-Walker (sobre residuo xi):   '); disp(D_yw_xi);