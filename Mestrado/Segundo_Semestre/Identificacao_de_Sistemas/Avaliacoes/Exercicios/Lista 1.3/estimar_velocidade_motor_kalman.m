%% Questao 6.1 - Filtro de Kalman Linear no Motor CC (3 casos)
if ~exist('ID', 'var')
    if exist('I', 'var')
        ID = I;
    else
        ID = 5; % ajuste para o seu ID caso nao esteja no workspace
    end
end

dados = dadosmotor(ID);
ra = dados(1);
la = dados(2);
kb = dados(3);
jm = dados(4);
k  = dados(5);
b  = dados(6);

Ts = 0.01; % periodo de amostragem (s)
A = [-ra/la, 0, -kb/la;
      0,     0,   1;
      k/jm,  0, -b/jm];
B = [1/la; 0; 0];
C = [0, 0, 1]; % velocidade angular x3 = d(theta)/dt
D = 0;

SYSC = ss(A, B, C, D);
SYSd = c2d(SYSC, Ts, 'zoh');
Ad = SYSd.A;
Bd = SYSd.B;
Cd = SYSd.C;

% Vetor de tempo e entrada nominal de 30 V
N = 500; % 5,00 s com Ts = 0.01 s (ajuste se desejar mais amostras)
t = (0:N-1)' * Ts;
u = 30 * ones(N, 1);

% Definicao dos 3 casos conforme enunciado
casos(1).nome = 'Caso a: Q = 0.01*ID, R = 0.01*ID (Confio muito no modelo e na medida)';
casos(1).Q = 0.01 * ID;
casos(1).R = 0.01 * ID;

casos(2).nome = 'Caso b: Q = 0.01*ID, R = 1*ID (Confio muito no modelo e pouco na medida)';
casos(2).Q = 0.01 * ID;
casos(2).R = 1.00 * ID;

casos(3).nome = 'Caso c: Q = 1*ID, R = 0.01*ID (Confio pouco no modelo e muito na medida)';
casos(3).Q = 1.00 * ID;
casos(3).R = 0.01 * ID;

% Matriz de entrada do ruido de processo (mesma dimensao de B ou identidade)
G = Bd;

rng('default');

for c = 1:length(casos)
    Q = casos(c).Q;
    R = casos(c).R;
    
    rng(ID, 'twister'); % mesma semente para comparacao justa entre os 3 casos
    w = sqrt(Q) * randn(N, 1);
    v = sqrt(R) * randn(N, 1);
    
    % Inicializacao
    x_est  = zeros(3, 1); % x[k|k]
    P      = G * Q * G';
    x_real = zeros(3, 1); % estado real com erro/ruido de modelagem
    x_det  = zeros(3, 1); % estado deterministico (sem ruido)
    
    vel_est  = zeros(N, 1); % velocidade estimada pelo FK
    vel_med  = zeros(N, 1); % velocidade medida (com ruido de modelagem e medicao)
    vel_real = zeros(N, 1); % velocidade real (deterministica / sem ruidos)
    cov_vel  = zeros(N, 1); % covariancia do erro de estimacao da velocidade
    ganho_v  = zeros(N, 1); % componente do ganho de Kalman associada a velocidade
    
    % Amostra inicial k = 1
    vel_real(1) = Cd * x_det;
    vel_med(1)  = Cd * x_real + v(1);
    vel_est(1)  = Cd * x_est;
    cov_vel(1)  = Cd * P * Cd';
    
    for idx = 1:(N-1)
        % 1. Simulacao da planta real (com ruido de processo) e deterministica (sem ruido)
        x_real = Ad * x_real + Bd * u(idx) + G * w(idx);
        x_det  = Ad * x_det  + Bd * u(idx);
        
        vel_real(idx+1) = Cd * x_det;
        vel_med(idx+1)  = Cd * x_real + v(idx+1);
        
        % 2. Etapa de predicao (Time update) do Filtro de Kalman
        x_pred = Ad * x_est + Bd * u(idx);
        P_pred = Ad * P * Ad' + G * Q * G';
        
        % 3. Etapa de atualizacao da medida (Measurement update)
        K_fk = (P_pred * Cd') / (Cd * P_pred * Cd' + R);
        x_est = x_pred + K_fk * (vel_med(idx+1) - Cd * x_pred);
        P = (eye(3) - K_fk * Cd) * P_pred;
        
        vel_est(idx+1) = Cd * x_est;
        cov_vel(idx+1) = Cd * P * Cd';
        ganho_v(idx+1) = K_fk(3); % ganho referente ao estado de velocidade (3.o estado)
    end
    
    err_med  = abs(vel_est - vel_med);
    err_real = abs(vel_est - vel_real);
    
    % 4 graficos para cada caso
    figure('Name', casos(c).nome);
    sgtitle(casos(c).nome);
    
    subplot(2, 2, 1);
    plot(t, cov_vel, 'b', 'LineWidth', 1.2);
    title('Covariancia do erro de estimacao da velocidade');
    xlabel('Tempo (s)'); ylabel('Variancia / Covariancia');
    grid on;
    
    subplot(2, 2, 2);
    plot(t, ganho_v, 'r', 'LineWidth', 1.2);
    title('Ganho do Filtro de Kalman (velocidade)');
    xlabel('Tempo (s)'); ylabel('Ganho K_v');
    grid on;
    
    subplot(2, 2, 3);
    plot(t, err_med, 'k', 'LineWidth', 1.1);
    title('|Velocidade estimada - Velocidade medida|');
    xlabel('Tempo (s)'); ylabel('Erro abs. (rad/s)');
    grid on;
    
    subplot(2, 2, 4);
    plot(t, err_real, 'm', 'LineWidth', 1.1);
    title('|Velocidade estimada - Velocidade real (det.)|');
    xlabel('Tempo (s)'); ylabel('Erro abs. (rad/s)');
    grid on;
end