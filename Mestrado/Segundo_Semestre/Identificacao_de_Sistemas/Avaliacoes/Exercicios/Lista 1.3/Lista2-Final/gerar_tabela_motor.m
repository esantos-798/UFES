% gerar_tabela_motor.m
% Script que gera a tabela de parâmetros do motor a partir da função dadosdadmotor

% Valores de corrente a serem testados (A)
I_vals = linspace(1, 10, 10); % 1 A até 10 A, 10 pontos

% Pre‑alocar matriz para os resultados
% Colunas: I, ra, la, fcem, jm, km, b
results = zeros(length(I_vals), 7);

for k = 1:length(I_vals)
    I = I_vals(k);
    % chama a função que já está no diretório
    dados = dadosdadmotor(I);
    % a função retorna vetor [ra; la; fcem; jm; km; b]
    results(k, :) = [I, dados(:)'];
end

% Salvar como CSV (compatível com Excel/Sheets)
csvwrite('motor_params.csv', results);

% Exibir as primeiras linhas para conferência
disp('Tabela de parâmetros do motor (primeiras 5 linhas)');
disp(array2table(results(1:5, :), 'VariableNames', {'I','ra','la','fcem','jm','km','b'}));
