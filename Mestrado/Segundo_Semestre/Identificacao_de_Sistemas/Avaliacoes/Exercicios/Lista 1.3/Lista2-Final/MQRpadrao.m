% Estimador dos mínimos quadrados recursivo
% aplicado a uma planta de segunda ordem
clear all
nit=20;%input(' Quantas iterações ? ');
for i=1:nit % Gerar sinais de entrada e ruído
if rand>0.5
u(i)=1;
else
u(i)=-1;
end
end
e=u*0.01;
p=1000*eye(4,4);teta=[0;0;0;0]; % Condições iniciais
for t=1:4
y(i)=0;erro(t)=0;
a1(t)=teta(1);a2(t)=teta(2);b0(t)=teta(3);b1(t)=teta(4);
end
for t=4:nit % Iteração da simulação
y(t)=1.5144*y(t-1)-0.5506*y(t-2)+0.599*u(t-1)+0.163*u(t-2)+e(t);
fi=[-y(t-1);-y(t-2);u(t-1);u(t-2)];
erro(t)=y(t)-teta'*fi; % Erro de estimação
k=p*fi/(1+fi'*p*fi); % Vetor de ganho
teta=teta+k*erro(t); % Vetor de parâmetros
p=(p-k*fi'*p); % Matriz de covariância
a1(t)=teta(1);a2(t)=teta(2);b0(t)=teta(3);b1(t)=teta(4);
end
t=1:nit; % Plotar os parâmetros estimados
subplot(221),plot(t,a1(t)),title('a1'),xlabel('amostragem');
subplot(222),plot(t,a2(t)),title('a2'),xlabel('amostragem');
subplot(223),plot(t,b0(t)),title('b0'),xlabel('amostragem');
subplot(224),plot(t,b1(t)),title('b1'),xlabel('amostragem');

%   Estimador da matriz estendida 
clear all 
nit=10;%input(' Quantas iterações ? '); 
for i=1:nit 
if rand>0.5 
u(i)=1; 
else 
u(i)=-1; 
end 
end 
e=u*0.1; 
lambda=1;p=1000*eye(6,6);teta=[0;0;0;0;0;0]; 
for t=1:6 
y(i)=0;w(i)=0;erro(t)=0; 
a1(t)=teta(1);a2(t)=teta(2);b0(t)=teta(3);b1(t)=teta(4); 
c1(t)=teta(5);c2(t)=teta(6); 
end 
for t=6:nit 
y(t)=1.5*y(t-1)-0.7*y(t-2)+u(t-1)+0.5*u(t-2)+e(t)-e(t-1)+0.2*e(t-2); 
fi=[-y(t-1);-y(t-2);u(t-1);u(t-2);w(t-1);w(t-2)]; 
erro(t)=y(t)-teta'*fi; 
k=p*fi/(lambda+fi'*p*fi); 
teta=teta+k*erro(t); 
p=(p-k*fi'*p)/lambda; 
w(t)=y(t)-teta'*fi; 
a1(t)=teta(1);a2(t)=teta(2);b0(t)=teta(3);b1(t)=teta(4); 
c1(t)=teta(5);c2(t)=teta(6); 
end 
t=1:nit; 
subplot(221),plot(t,a1(t)),title('a1'),xlabel('amostragem'); 
subplot(222),plot(t,a2(t)),title('a2'),xlabel('amostragem'); 
subplot(223),plot(t,b0(t)),title('b0'),xlabel('amostragem'); 
subplot(224),plot(t,b1(t)),title('b1'),xlabel('amostragem'); 