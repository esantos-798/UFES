clear all
% %A = [1.1269   -0.4940    0.1129,		
%         1.0000         0            0,
%           0           1.0000        0];
%  
% %B = [-0.3832      0.5919      0.5191]';  
% A=Ad;
% B=Bd;
% 
 T = [1 1 1]';
%  
% C = [1 0 0];   
% C=Cd
%  
% D = 0;
% D=Dd
I=5;
dados=dadosmotor(I);
ra=dados(1);
la=dados(2);
kb=dados(3);
jm=dados(4);
k=dados(5);
b=dados(6);
Ts=0.01 %periodo de amostragem
A=[-ra/la 0 -kb/la; 0 0 1;k/jm 0 -b/jm];
B=[1/la;0;0];
C=[0 0 1];
D=[0];
SYSC=ss(A,B,C,D);
SYSd=c2d(SYSC,Ts,'zoh');
Ad=SYSd.A;
Bd=SYSd.B;
Cd=SYSd.C;
Dd=SYSd.D;
A=Ad;
B=Bd;
C=Cd;
D=Dd;

% The time varying Kalman filter has the following update equations
% Time update: x[n+1|n] = Ax[n|n] + Bu[n]
% P[n+1|n] = AP[n|n]A’ + B*Q*B’
%
% 
% Measurement update:
% M[n] = P[n|n-1] C’ (CP[n|n-1]C’+R)-1                  (M=K)
% x[n|n] = x[n|n-1] + M[n](yv[n] - Cx[n|n-1])       
% P[n|n] = (I-M[n]C) P[n|n-1]          
% function KALMAN.
% This function determines the optimal
% steady-state filter gain M based on the process noise
% covariance Q and the sensor noise covariance R.
% First specify the plant + noise model.
% CAUTION: set the sample time to -1 to mark plant
% as discrete

%sys = ss(A,B,C,D,-1);
 
% Enter the process noise covariance:
Q = .01;
% Enter the sensor noise covariance:
R = 1;
%Confio muito no modelo e na medida Q=0.01 e R=0.01
%Confio muito no modelo e pouco na medida Q=0.01 e R=1
%Confio pouco no modelo e muito na medida Q=1 e R=0.01
 
% Generate a sinusoidal input vector (known)
t = [0:0.1:100]';
u = 30*ones(length(t),1); %sin(t/5);

% Generate process noise and sensor noise vectors
randn('seed',0)
w = sqrt(Q)*randn(length(t),1);
v = sqrt(R)*randn(length(t),1);
 

 
% Now implement the filter recursions in a FOR loop:
P=Bd*Q*Bd'; 					% Initial error covariance
xo(:,1)=zeros(3,1);% Initial condition on the state
xp=zeros(3,1);% Initial condition on the state
xr=zeros(3,1);
xd=zeros(3,1);
yp = zeros(length(t),1);
ycov = zeros(length(t),1);
yr=yp;
y0=yp;
ym=yp;
for i=1:(length(t)-1)
% Previsão
P = Ad*P*Ad'+ T*Q*T'; % covariância do erro de estimação de estado à priori (equação 10.c da transparência)
xp=Ad*xo +Bd*u(i); % previsão do estado a priori
yp(i+1)=Cd*xp; % Estimação da saída à priori
% Measurement update
xr=Ad*xr+ Bd*u(i) + T *w(i); %  estado real não medido
yr(i+1)=Cd*xr; %saída real 
ym(i+1)=Cd*xr + v(i); %saída medida 
Mn = P*Cd'/(Cd*P*Cd'+R); % ganho de Kalman  (equação (11) da transparência)
xo = xp + Mn*(ym(i+1)-yp(i+1)); 	% x[n|n] estimação do estado a posteriori (equação (12) da transparência)
yo(i+1) = Cd*xo; % saída filtrada
P = (eye(3)-Mn*Cd)*P; % Covariância do erro de estimação de estado a posteriori (equação (15) da transparência)
ganho(:,i+1)=Mn; 
errcov(i) = Cd*P*Cd';
xd=Ad*xd+Bd*u(i); %estado determinístico (sem ruido)
yd(i+1)=Cd*xd; %saída determinística (sem ruidos no estado e na saída)
end
%
% Let’s see how this filter works by generating some data and
% comparing the filtered response with the true plant response.
% Compare true response with filtered response
figure, plot(t,yr,'b',t,yo,'r',t,ym,'g',t,yd,'y'),
xlabel('No. of samples'), ylabel('Output')
legend('y real','y filtrado','y medido','y deterministico')
title('Resposta com o Filtro de kalman')
pause
z1=ym-yr;
z2=ym-yo';
 figure, plot(t,z1,'g',t,z2,'r'),
 legend('erro de y = ruido na saída','erro de filtragem de y')
 %da planta real sai y, mas quando se mede, tem-se yv, medida com ruído
 xlabel('No. of samples'), ylabel('Error')
pause
for i=1:20
 N=10,000; % Do N times.
m=yo(i); sigma=sqrt(errcov(i)); % Set mean and variance.
x=m+sigma*randn(1,N); % Produce N random numbers.
left=-4.5; width=1; right=14.5; % Set bin parameters.
bins=[left:width:right]; % Create bins with centers at
% left, left+width,..., right.
[yvalues,xvalues]=hist(x,bins); % Define xvalues and yvalues.
yvalues=yvalues/(N*width); % Normalize to produce
% probability densities

%bar(xvalues,yvalues); % Plot bar graph.
z=[left-width/2:width/10:right+width/2];
pdf=exp(-(z-m).^2/(2*sigma^2)); % Compute true PDF
pdf=pdf/sqrt(2*pi*sigma^2); % Place plot of true PDF on
plot(z,pdf) % top of histogram.
xlabel('x')
ylabel('f_X(x)')
pause
 end