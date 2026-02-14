
% Load Data (assuming your data is in an Excel file named 'your_data.xlsx')
filename = 'CVD_result table.xlsx';
data = readtable(filename);
% Display the variable names MATLAB is using
disp('MATLAB Variable Names:');
disp(data.Properties.VariableNames);
% Based on the output above, update the variable names below
% Example (replace with the actual names MATLAB is using):
variable_names = {'Temp', 'Hours', 'Thickness', 'porosity___', 'hardness_MHV_', 
'Roughness_Micron_'};
% Ensure all specified variables exist in the table
if all(ismember(variable_names, data.Properties.VariableNames))
data = rmmissing(data(:, variable_names));
else
error('One or more specified variable names do not exist in the table.');
end
% Extract Input and Output Variables
X = data{:, {'Temp', 'Hours', 'Thickness'}};
y_roughness = data{:, 'Roughness_Micron_'};
y_porosity = data{:, 'porosity___'};
y_hardness = data{:, 'hardness_MHV_'};
% Normalize Data using min-max scaling
min_X = min(X);
max_X = max(X);
X_norm = (X - min_X) ./ (max_X - min_X);
min_y_roughness = min(y_roughness);
max_y_roughness = max(y_roughness);
y_roughness_norm = (y_roughness - min_y_roughness) ./ (max_y_roughness - min_y_roughness);
min_y_porosity = min(y_porosity);
max_y_porosity = max(y_porosity);
y_porosity_norm = (y_porosity - min_y_porosity) ./ (max_y_porosity - min_y_porosity);
min_y_hardness = min(y_hardness);
max_y_hardness = max(y_hardness);
y_hardness_norm = (y_hardness - min_y_hardness) ./ (max_y_hardness - min_y_hardness);
% Split Data (80% train, 20% test)
rng('default'); % For reproducibility
cv = cvpartition(size(X_norm, 1), 'HoldOut', 0.2);
train_idx = training(cv);
test_idx = test(cv);
X_train = X_norm(train_idx, :);
X_test = X_norm(test_idx, :);
y_roughness_train = y_roughness_norm(train_idx, :);
y_roughness_test = y_roughness_norm(test_idx, :);
y_porosity_train = y_porosity_norm(train_idx, :);
y_porosity_test = y_porosity_norm(test_idx, :);
y_hardness_train = y_hardness_norm(train_idx, :);
y_hardness_test = y_hardness_norm(test_idx, :);
% Train Linear Regression Models
model_roughness = fitlm(X_train, y_roughness_train);
model_porosity = fitlm(X_train, y_porosity_train);
model_hardness = fitlm(X_train, y_hardness_train);
% Evaluate Models
fprintf('\n--- Model Evaluation ---\n');
function evaluateModel(model, X_test_norm, y_test_norm, min_y, max_y, target_name)
y_pred_norm = predict(model, X_test_norm);
y_pred_orig = y_pred_norm .* (max_y - min_y) + min_y;
y_test_orig = y_test_norm .* (max_y - min_y) + min_y;
mse = mean((y_test_orig - y_pred_orig).^2);
r2 = 1 - sum((y_test_orig - mean(y_test_orig)).^2) / sum((y_test_orig - mean(y_test_orig)).^2);
fprintf('\n--- %s Model ---\n', target_name);
fprintf('Mean Squared Error (MSE): %.2f\n', mse);
fprintf('R-squared (R²): %.2f\n', r2);
end
evaluateModel(model_roughness, X_test, y_roughness_test, min(y_roughness), max(y_roughness), 'Roughness');
evaluateModel(model_porosity, X_test, y_porosity_test, min(y_porosity), max(y_porosity), 'Porosity');
evaluateModel(model_hardness, X_test, y_hardness_test, min(y_hardness), max(y_hardness), 'Hardness');
% --- MULTI-OBJECTIVE GENETIC ALGORITHM --
POP_SIZE = 50;
N_GEN = 40;
MUTATION_RATE = 0.2;
CROSSOVER_RATE = 0.7;
TOURNAMENT_SIZE = 3;
N_GENES = 3; % Temp, Hours, Thickness
% Weights for each objective - YOU NEED TO DEFINE THESE!
W_ROUGHNESS = 0.33;
W_POROSITY = 0.33;
W_HARDNESS = 0.34;
 
% Initialize Population
population = rand(POP_SIZE, N_GENES);
 
best_fitness_per_gen_multi = zeros(1, N_GEN);
 
for gen = 1:N_GEN
    % Evaluate Fitness
    fitnesses_multi = zeros(1, POP_SIZE);
    for i = 1:POP_SIZE
        individual_norm = population(i, :);
        predicted_roughness_norm = predict(model_roughness, individual_norm);
        predicted_porosity_norm = predict(model_porosity, individual_norm);
        predicted_hardness_norm = predict(model_hardness, individual_norm);
 
        fitnesses_multi(i) = (W_ROUGHNESS * (-predicted_roughness_norm) + ...
                           W_POROSITY * (-predicted_porosity_norm) + ...
                           W_HARDNESS * (predicted_hardness_norm));
    end
 
    best_fitness_per_gen_multi(gen) = max(fitnesses_multi);
 
    % Selection (Tournament)
    selected = zeros(POP_SIZE, N_GENES);
    for i = 1:POP_SIZE
        aspirants_idx = randi(POP_SIZE, 1, TOURNAMENT_SIZE);
        best_idx = aspirants_idx(1);
        for j = 2:TOURNAMENT_SIZE
            if fitnesses_multi(aspirants_idx(j)) > fitnesses_multi(best_idx)
                best_idx = aspirants_idx(j);
            end
        end
        selected(i, :) = population(best_idx, :);
    end
 
    % Crossover
    children = zeros(POP_SIZE, N_GENES);
    for i = 1:2:POP_SIZE
        parent1 = selected(i, :);
        parent2 = selected(i+1, :);
        if rand() < CROSSOVER_RATE
            mask = rand(1, N_GENES) < 0.5;
            child1 = parent1;
            child1(mask) = parent2(mask);
            child2 = parent2;
            child2(mask) = parent1(mask);
            children(i, :) = child1;
            children(i+1, :) = child2;
        else
            children(i, :) = parent1;
            children(i+1, :) = parent2;
        end
    end
 
    % Mutation
    for i = 1:POP_SIZE
        for j = 1:N_GENES
            if rand() < MUTATION_RATE
                children(i, j) = min(max(children(i, j) + randn() * 0.1, 0), 1);
            end
        end
    end
 
    population = children;
end
 
% Get Best Individual
[best_fitness_multi, best_idx_multi] = max(fitnesses_multi);
best_individual_norm_multi = population(best_idx_multi, :);
 
% Inverse Transform Best Input Values
best_input_values_multi = best_individual_norm_multi .* (max_X - min_X) + min_X;
 
% Predict Outputs for Best Individual
best_predicted_roughness_norm = predict(model_roughness, best_individual_norm_multi);
best_predicted_porosity_norm = predict(model_porosity, best_individual_norm_multi);
best_predicted_hardness_norm = predict(model_hardness, best_individual_norm_multi);
 
best_predicted_roughness = best_predicted_roughness_norm .* (max_y_roughness - min_y_roughness) + min_y_roughness;
best_predicted_porosity = best_predicted_porosity_norm .* (max_y_porosity - min_y_porosity) + min_y_porosity;
best_predicted_hardness = best_predicted_hardness_norm .* (max_y_hardness - min_y_hardness) + min_y_hardness;
 
% Print Results
fprintf('\n--- Multi-Objective Optimization Results ---\n');
fprintf('Best Input Parameters:\n');
fprintf('  Temperature: %.2f °C\n', best_input_values_multi(1));
fprintf('  Hours: %.2f\n', best_input_values_multi(2));
fprintf('  Thickness: %.2f µm\n', best_input_values_multi(3));
fprintf('Predicted Roughness: %.2f Micron\n', best_predicted_roughness);
fprintf('Predicted Porosity: %.2f %%\n', best_predicted_porosity);
fprintf('Predicted Hardness: %.2f MHV\n', best_predicted_hardness);
 
% --- PLOTTING --
figure;
plot(1:N_GEN, best_fitness_per_gen_multi, '-o');
title('Multi-Objective Optimization - Fitness Over Generations');
xlabel('Generation');
ylabel('Best Fitness (Weighted Sum)');
grid on;
 
% Plot Input vs. Output (holding other parameters at their mean)
input_ranges = {linspace(min(X(:, 1)), max(X(:, 1)), 100), ... % Temp
                linspace(min(X(:, 2)), max(X(:, 2)), 100), ... % Hours
                linspace(min(X(:, 3)), max(X(:, 3)), 100)};    % Thickness
input_labels = {'Temperature (°C)', 'Hours', 'Thickness (µm)'};
output_labels = {'Roughness (Micron)', 'Porosity (%)', 'Hardness (MHV)'};
models = {model_roughness, model_porosity, model_hardness};
output_mins = {min(y_roughness), min(y_porosity), min(y_hardness)};
output_maxs = {max(y_roughness), max(y_porosity), max(y_hardness)};
colors = {'red', 'green', 'blue'};
 
figure;
tiledlayout(3, 3);
 
for i = 1:3 % Input parameters
    for j = 1:3 % Output properties
        nexttile;
        input_range = input_ranges{i}';
        other_means_norm = mean(X_norm); % Use normalized means
 
        input_eval_norm = zeros(length(input_range), 3);
        if i == 1
            input_eval_norm(:, 1) = (input_range - min_X(1)) / (max_X(1) - min_X(1));
            input_eval_norm(:, 2) = other_means_norm(2);
            input_eval_norm(:, 3) = other_means_norm(3);
        elseif i == 2
            input_eval_norm(:, 1) = other_means_norm(1);
            input_eval_norm(:, 2) = (input_range - min_X(2)) / (max_X(2) - min_X(2));
            input_eval_norm(:, 3) = other_means_norm(3);
        else % i == 3
            input_eval_norm(:, 1) = other_means_norm(1);
            input_eval_norm(:, 2) = other_means_norm(2);
            input_eval_norm(:, 3) = (input_range - min_X(3)) / (max_X(3) - min_X(3));
        end
 
        output_pred_norm = predict(models{j}, input_eval_norm);
        output_pred_orig = output_pred_norm .* (output_maxs{j} - output_mins{j}) + output_mins{j};
 
        plot(input_range, output_pred_orig, colors{j});
        xlabel(input_labels{i});
        ylabel(['Predicted ', output_labels{j}]);
title([input_labels{i}, ' vs. Predicted ', output_labels{j}]);
grid on;
end
end