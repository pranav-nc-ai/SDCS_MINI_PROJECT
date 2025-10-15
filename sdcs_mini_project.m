clc; 
clear all; 
close all; % Cleanup environment 

% 1. System Parameters and Configuration
Fs = 100000;         % Sampling Frequency (Hz) - High enough for FM/BPSK carriers
T_sig = 0.05;        % Signal duration (seconds)
t = 0:1/Fs:T_sig - 1/Fs; % Time vector
N_samples = length(t);
N_train_per_class = 50; % Number of training samples per modulation type
N_test_per_class = 10;  % Number of testing samples per modulation type
N_total_samples = 3 * (N_train_per_class + N_test_per_class);

% Carrier Frequencies
Fc_AM = 10000;       % AM Carrier
Fc_FM = 20000;       % FM Carrier
Fc_BPSK = 30000;     % BPSK Carrier

% Modulation Parameters
Fm = 1000;           % Message signal frequency
Mod_Index_FM = 5;    % FM Modulation Index
Fdev_FM = Mod_Index_FM * Fm; % FM Frequency Deviation
Baud_Rate = 500;     % BPSK symbol rate (bits/sec)

% Feature Matrix Initialization: [Bandwidth, Peak_Power, Class_Label]
feature_matrix = zeros(N_total_samples, 3);
sample_index = 1;

% Define Class Labels: 1=AM, 2=FM, 3=BPSK
Class_Labels = [1, 2, 3];

% 2. Signal Generation and Feature Extraction (Data Collection)

for class_label = Class_Labels % Loop through AM, FM, BPSK
    
    % Total samples to generate for the current class
    N_samples_class = N_train_per_class + N_test_per_class; 
    
    for i = 1:N_samples_class
        
        % --- A. Generate Time Domain Signal ---
        if class_label == 1 % Amplitude Modulation (AM)
            % Message signal (random amplitude)
            msg = (0.5 * rand() + 0.5) * cos(2*pi*Fm*t); 
            % Carrier signal (Ex. 2)
            carrier = cos(2*pi*Fc_AM*t);
            % AM Modulated Signal 
            sig = (1 + msg) .* carrier;

        elseif class_label == 2 % Frequency Modulation (FM)
            % Message signal (simple sine wave)
            msg = cos(2*pi*Fm*t); 
            % FM Modulated Signal (Unit 2, Ex. 9 theory)
            sig = cos(2*pi*Fc_FM*t + (Fdev_FM/Fm) * sin(2*pi*Fm*t));

        elseif class_label == 3 % Binary Phase Shift Keying (BPSK)
            % Random binary data stream
            N_bits = T_sig * Baud_Rate;
            bits = randi([0 1], 1, N_bits);
            bits(bits==0) = -1; % Map 0 to -1 for BPSK/antipodal signaling
            
            % Upsample bits to signal length
            t_bit = 0:1/Baud_Rate:T_sig - 1/Baud_Rate;
            msg_bpsk = interp1(t_bit, bits, t, 'previous', 'extrap'); % Square wave data stream 
            
            % Carrier signal
            carrier = cos(2*pi*Fc_BPSK*t);
            % BPSK Modulated Signal 
            sig = msg_bpsk .* carrier;
        end

        % --- B. Compute FFT for Feature Extraction 
        sig_fft = abs(fftshift(fft(sig)));
        f = linspace(-Fs/2, Fs/2, N_samples);
        
        % --- C. Feature Extraction ---
        
        % Feature 1: Peak Power/Magnitude
        [peak_mag, peak_idx] = max(sig_fft);
        feature_matrix(sample_index, 2) = peak_mag;

        % Feature 2: Bandwidth (Simple Threshold-based)
        % Find the band where power is > 5% of the peak power
        threshold = 0.05 * peak_mag;
        active_indices = find(sig_fft > threshold);
        
        if isempty(active_indices)
            BW = 0; % Edge case
        else
            BW = f(active_indices(end)) - f(active_indices(1));
        end
        feature_matrix(sample_index, 1) = BW;

        % Feature 3: Class Label
        feature_matrix(sample_index, 3) = class_label;
        
        sample_index = sample_index + 1;
        
        % --- D. Plotting (Example for Visualization) ---
        if i == 1 && class_label == 3 % Plot first BPSK signal and spectrum
            figure(1);
            subplot(2,1,1);
            plot(t, sig);
            title(['Example ', num2str(class_label), ': BPSK Time Domain Signal']);
            xlabel('Time (s)'); ylabel('Amplitude'); grid on;
            
            subplot(2,1,2);
            plot(f, sig_fft);
            title(['Example ', num2str(class_label), ': BPSK Spectrum (FFT)']);
            xlabel('Frequency (Hz)'); ylabel('Magnitude'); 
            axis([-50000 50000 0 max(sig_fft)*1.1]); grid on;
        end
    end
end

% 3. AI Classification (k-Nearest Neighbors) (CO4)

% --- A. Prepare Data ---
Features = feature_matrix(:, 1:2); % [Bandwidth, Peak_Power]
Labels = feature_matrix(:, 3);     % [1, 2, 3]

% Create Training and Test Indices
Train_Indices = [];
Test_Indices = [];

for class_label = Class_Labels
    % Indices for the current class
    Class_All_Indices = find(Labels == class_label); 
    
    % Select N_train samples for training, the rest for testing
    Train_Indices = [Train_Indices; Class_All_Indices(1:N_train_per_class)];
    Test_Indices = [Test_Indices; Class_All_Indices(N_train_per_class+1:end)];
end

Train_Features = Features(Train_Indices, :);
Train_Labels = Labels(Train_Indices);
Test_Features = Features(Test_Indices, :);
Test_Labels = Labels(Test_Indices);

% --- B. Train k-NN Classifier ---
% k-NN is simple and effective for this type of feature space.
k_value = 5; 
disp('Training k-NN Classifier...');

% NOTE: Assumes the Statistics and Machine Learning Toolbox is installed.
% If not available, replace with a custom classifier function or use a custom threshold-based method.
try
    Mdl = fitcknn(Train_Features, Train_Labels, 'NumNeighbors', k_value);
    
    % --- C. Predict and Evaluate ---
    Predicted_Labels = predict(Mdl, Test_Features);
    
    % Calculate Accuracy
    Accuracy = sum(Predicted_Labels == Test_Labels) / length(Test_Labels) * 100;
    
    % --- D. Results Visualization (Feature Scatter Plot) ---
    figure(2);
    gscatter(Features(:,1), Features(:,2), Labels, 'bgr', 'osd');
    title('Signal Feature Space: Bandwidth vs. Peak Power');
    xlabel('Bandwidth (Hz)'); ylabel('Peak Magnitude (FFT)');
    legend('AM', 'FM', 'BPSK', 'Location', 'Best');
    grid on;

    % --- E. Display Results  ---
    disp('======================================================');
    disp('AI Signal Classification Results:');
    disp(['  Total Test Samples: ', num2str(length(Test_Labels))]);
    disp(['  Classifier Used: k-Nearest Neighbors (k=', num2str(k_value), ')']);
    disp(['  Classification Accuracy: ', num2str(Accuracy), '%']);
    disp('======================================================');

catch ME
    disp('======================================================');
    disp('!! TOOLBOX ERROR !!');
    disp('The k-NN classifier function (fitcknn) requires the Statistics and Machine Learning Toolbox.');
    disp('If the toolbox is not available, proceed with Manual Analysis of the Feature Plot (Figure 2).');
    disp('======================================================');
end