%% Questao 6.2 - Linearizacao do Motor CC com torque nao linear (k_nl * ia^2)
if ~exist('ID', 'var')
    if exist('I', 'var')
        ID = I;
    else
        ID = 5;
    end
end

% Ajuste para dadosmotor(ID) ou dadosdadmotor(ID) conforme sua funcao local
dados = dadosmotor(ID);
ra = dados(1);
la = dados(2);
kb = dados(3);
jm = dados(4);
km = dados(5); % cte da mola (se o modelo nao linear tiver mola, inclua -km*x(2)/jm em f_cont)
b  = dados(6);

Ts = 0.01;
N  = 500;
t  = (0:N-1)' * Ts;
u  = 30 * ones(N, 1);

% Constante do torque quadrático (ajuste conforme o enunciado da lista)
k_nl = 1.0;

% Ponto de operacao nominal (ex.: regime permanente com ia_0 = 0 ou equilibrio para u0 = 30 V)
% Em regime permanente sem carga de mola (x3_dot = 0 => ia_0 = sqrt((b/k_nl)*x3_0) e kb*x3_0 + ra*ia_0 = u0):
u0   = 30;
x1_0 = 0; % ajuste se desejar linearizar em torno de uma corrente/velocidade especifica
x2_0 = 0;
x3_0 = 0;
x0   = [x1_0; x2_0; x3_0];

% Matrizes linearizadas continuas em torno de (x0, u0)
A_lin = [-ra/la,            0,   -kb/la;
    0,                0,    1;
    2*k_nl*x1_0/jm,   0,   -b/jm];

B_lin = [1/la;
    0;
    0];

C_lin = [0, 0, 1];
D_lin = 0;

sys_c_lin = ss(A_lin, B_lin, C_lin, D_lin);
sys_d_lin = c2d(sys_c_lin, Ts, 'zoh');
Ad_lin = sys_d_lin.A;
Bd_lin = sys_d_lin.B;
Cd_lin = sys_d_lin.C;

disp('A_lin ='); disp(A_lin);
disp('B_lin ='); disp(B_lin);
disp('Ad_lin ='); disp(Ad_lin);
disp('Bd_lin ='); disp(Bd_lin);