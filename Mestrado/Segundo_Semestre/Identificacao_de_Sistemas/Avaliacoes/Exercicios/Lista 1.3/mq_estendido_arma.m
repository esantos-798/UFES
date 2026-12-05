%% Questao 4 - MQ Estendido (ELS) em Processo ARMA
[A3, B3, C3] = polifun3(ID);
model3 = poly2th(A3, B3, C3, [1], [1]);

N4 = length(sbpa);
rng(ID);
a4 = sqrt(0.1 * ID) * randn(N4, 1);
y3 = idsim([sbpa' a4], model3);
z3 = [sbpa' y3];

na3 = length(A3) - 1;
nb3 = length(B3); % se B3 tiver atraso inicial 0, ajustar nk = 1 e nb = length(B3)-1
if B3(1) == 0
    nk3 = 1;
    nb3_est = length(B3) - 1;
else
    nk3 = 0;
    nb3_est = length(B3);
end
nc3_real = length(C3) - 1;

disp('--- Polinomios Reais (polifun3) ---');
disp('A3:'); disp(A3);
disp('B3:'); disp(B3);
disp('C3:'); disp(C3);

% 1. MQ Padrao (nc = 0 -> equivalente a ARX)
sys_mq = arx(z3, [na3, nb3_est, nk3]);
[A_mq, B_mq] = th2poly(sys_mq);
disp('MQ Padrao (nc=0) - A_mq:'); disp(A_mq);
disp('MQ Padrao (nc=0) - B_mq:'); disp(B_mq);

% 2. MQ Estendido (ARMAX) variando nc = 1, 2, ... ate eliminar polarizacao
for nc_test = 1:max(3, nc3_real)
    sys_els = armax(z3, [na3, nb3_est, nc_test, nk3]);
    [A_els, B_els, C_els] = th2poly(sys_els);
    fprintf('\n--- MQ Estendido (nc = %d) ---\n', nc_test);
    disp('A_els:'); disp(A_els);
    disp('B_els:'); disp(B_els);
    disp('C_els:'); disp(C_els);
end