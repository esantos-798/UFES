model2 = poly2th([1], B2, [1], D2, A2, 0.1*ID);
%x2=length(sbpa);
y2 = idsim([sbpa' a],model2);%simulação do modelo real
z2=[sbpa' y2];
na=3;
nb=2;nc=1;nk=0;
SYS2 = arx(z2,[na nb nk]);%MQ padrão
yy2 = idsim([sbpa' a],SYS2);
plot(t,yy2,'r',t,y2,'b');