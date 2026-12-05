z1=[sbpa' y];
SYS1 = bj33331;
%% Na interface grafica do ident, SYS1 é o modelo transferido para o workspace do matlab no for% em seguida fazer load('SYS1.mat')
x=length(sbpa);
e = sqrt(0.1)*randn(x,1); %ruido branco gaussiano com variância = 0,1
yy1 = idsim([sbpa' e],SYS1);
figure;
plot(t,yy1,'r',t,y,'b');
legend('Saída Estimada (BJ)', 'Saída Real');
xlabel('Tempo (s)');
ylabel('Amplitude');
[A, B, C, D, F, LAM, T] = th2poly(SYS1)