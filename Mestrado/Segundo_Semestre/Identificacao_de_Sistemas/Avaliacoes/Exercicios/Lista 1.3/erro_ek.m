ID = 5;
x2=length(sbpa);
a = sqrt(0.1*ID)*randn(x2,1);
%d1 = 0.5;
d1=0.5^(ID/10);

% Inicializa o sinal AR
e = zeros(x2,1);
% Simulação do AR(1)
for k = 3:x2
    e(k) = d1*e(k-1) + a(k);
end
% Plota o sinal AR(1)
figure;
plot(e);
title('Sinal AR(1) simulado');
xlabel('Amostra');
ylabel('Amplitude');