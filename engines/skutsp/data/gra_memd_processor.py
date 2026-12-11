import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
import time

try:
    from models.memd_imp import memd
    MEMD_AVAILABLE = True
except ImportError:
    MEMD_AVAILABLE = False
    print("Warning: MEMD package not available")

try:
    from PyEMD import EMD

    EMD_AVAILABLE = True
except ImportError:
    EMD_AVAILABLE = False
    print("Warning: PyEMD package not available")


class GRA_Decomposition_Preprocessor:
    """
    GRA+ Decomposition Method Preprocessor
    Supports both MEMD and EMD decomposition methods
    """

    def __init__(self, target_column='num', gra_top_k=5, decomposition_num=10,
                 decomposition_method='memd'):
        self.target_column = target_column
        self.gra_top_k = gra_top_k
        self.decomposition_num = decomposition_num
        self.decomposition_method = decomposition_method
        self.selected_features = []

        if decomposition_method == 'memd' and not MEMD_AVAILABLE:
            raise ImportError("MEMD package is required but not available")
        if decomposition_method == 'emd' and not EMD_AVAILABLE:
            raise ImportError("PyEMD package is required but not available")

    def gray_relational_analysis(self, df, target_col):
        """GRA Grey Relational Analysis"""

        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col not in numeric_columns:
            raise ValueError(f"Target column'{target_col}' Not in the numeric column")

        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(df[numeric_columns])
        data_scaled = pd.DataFrame(data_scaled, columns=numeric_columns)

        target_series = data_scaled[target_col].values
        feature_columns = [col for col in numeric_columns if col != target_col]

        relational_grades = {}

        for feature in feature_columns:
            compare_series = data_scaled[feature].values
            delta = np.abs(target_series - compare_series)
            min_delta = np.min(delta)
            max_delta = np.max(delta)
            rho = 0.5

            if max_delta == 0:
                relational_coeff = np.ones_like(delta)
            else:
                relational_coeff = (min_delta + rho * max_delta) / (delta + rho * max_delta)

            relational_grade = np.mean(relational_coeff)
            relational_grades[feature] = relational_grade

        sorted_features = sorted(relational_grades.items(), key=lambda x: x[1], reverse=True)

        print("=== GRA Grey Relational Analysis Results ===")
        for feature, grade in sorted_features[:min(10, len(sorted_features))]:
            print(f"{feature}: {grade:.4f}")

        selected = [target_col]
        if self.gra_top_k > 1:
            selected.extend([feature for feature, _ in sorted_features[:self.gra_top_k - 1]])

        print(f"GRA Selected Features: {selected}")
        return selected, relational_grades


    def memd_decomposition_optimized(self, df, selected_features, downsample_factor=50):
        """MEMD Multivariate Empirical Mode Decomposition"""
        print(f">>> Start MEMD decomposition and processing {len(selected_features)} Features...")

        data = df[selected_features].values
        print(f"Original data shape: {data.shape}")

        if downsample_factor > 1:
            original_length = len(data)
            data = data[::downsample_factor, :]

        data_processed = self.preprocess_data_for_memd(data)

        n_samples, n_features = data_processed.shape
        original_features = n_features

        if n_features < 3:
            data_processed = self.expand_channels_with_variation(data_processed)

        try:
            print("Start MEMD calculations...")
            start_time = time.time()

            imfs = memd(data_processed, 64, 'stop', [0.05, 0.75, 0.05])

            end_time = time.time()
            print(f"MEMD calculation completed, time elapsed: {end_time - start_time:.2f} Second")
            print(f"Obtain the IMF shape: {imfs.shape}")

            if downsample_factor > 1:
                imfs_upsampled = self.upsample_imfs(imfs, original_length, downsample_factor)
                imfs = imfs_upsampled

            enhanced_df = df.copy()
            n_imfs_to_keep = min(imfs.shape[0], self.decomposition_num)

            for i, col_name in enumerate(selected_features):
                for j in range(n_imfs_to_keep):
                    imf_col_name = f"{col_name}_IMF_{j + 1}"

                    if j < imfs.shape[0] and i < imfs.shape[1]:
                        imf_data = imfs[j, i, :]

                        if len(imf_data) == len(enhanced_df):
                            enhanced_df[imf_col_name] = imf_data
                        else:
                            enhanced_df[imf_col_name] = np.interp(
                                np.linspace(0, len(imf_data) - 1, len(enhanced_df)),
                                np.arange(len(imf_data)),
                                imf_data
                            )
                    else:
                        enhanced_df[imf_col_name] = 0

            final_features = [col for col in enhanced_df.columns
                              if not col.startswith('Unnamed') and
                              col not in ['sku_id', 'store_id', 'date']]

            print(f">>> MEMD decomposition complete, generating {len(final_features)} Features")
            return enhanced_df, final_features, imfs

        except Exception as e:
            print(f"MEMD decomposition failed.: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError('MEMD failed; automatic fallback to EMD is disabled in this package.') from e

    def upsample_imfs(self, imfs, target_length, downsample_factor):

        n_imfs, n_channels, current_length = imfs.shape
        imfs_upsampled = np.zeros((n_imfs, n_channels, target_length))

        for i in range(n_imfs):
            for j in range(n_channels):

                from scipy.interpolate import CubicSpline

                x_old = np.linspace(0, target_length - 1, current_length)
                x_new = np.arange(target_length)

                cs = CubicSpline(x_old, imfs[i, j, :])
                imfs_upsampled[i, j, :] = cs(x_new)

        return imfs_upsampled

    def preprocess_data_for_memd(self, data):
        data_processed = data.copy()

        for i in range(data_processed.shape[1]):
            x = np.arange(len(data_processed))
            if len(x) > 10:
                coeffs = np.polyfit(x, data_processed[:, i], 3)
                trend = np.polyval(coeffs, x)
                data_processed[:, i] = data_processed[:, i] - trend

        for i in range(data_processed.shape[1]):
            mean_val = np.mean(data_processed[:, i])
            std_val = np.std(data_processed[:, i])
            if std_val > 0:
                data_processed[:, i] = (data_processed[:, i] - mean_val) / std_val

        for i in range(data_processed.shape[1]):
            std_val = np.std(data_processed[:, i])
            if std_val > 0:
                noise_level = std_val * 0.01
                noise = np.random.normal(0, noise_level, data_processed.shape[0])
                data_processed[:, i] = data_processed[:, i] + noise

        return data_processed

    def expand_channels_with_variation(self, data):

        data_expanded = data.copy()
        n_samples, n_features = data_expanded.shape

        while data_expanded.shape[1] < 3:

            last_col = data_expanded[:, -1].reshape(-1, 1)

            if data_expanded.shape[1] == 1:

                new_channel = np.roll(last_col, 10)
            else:

                new_channel = last_col * 0.95 + np.random.normal(0, 0.05, last_col.shape)

            data_expanded = np.hstack([data_expanded, new_channel])

        return data_expanded


    def emd_decomposition(self, df, selected_features):
        """Empirical Mode Decomposition (EMD) - Decomposition only on the target column"""
        print(f">>> Start EMD decomposition and process the target column.: {self.target_column}")

        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}'Not present in the data")


        base_columns = ['sku_id', 'store_id', 'date'] if 'sku_id' in df.columns else []
        if 'store_id' not in df.columns:
            base_columns = [col for col in base_columns if col != 'store_id']
        if 'date' not in df.columns:
            base_columns = [col for col in base_columns if col != 'date']

        all_columns = base_columns + selected_features

        enhanced_df = df[all_columns].copy()

        try:
            num_data = enhanced_df[self.target_column].values
            emd = EMD()
            imfs = emd.emd(num_data)

            print(f"EMD decomposition complete, yielding {imfs.shape[0]} IMF components")


            n_imfs_to_keep = min(imfs.shape[0], self.decomposition_num)
            if n_imfs_to_keep < self.decomposition_num:
                print(f"Warning: Only obtain {n_imfs_to_keep} One IMF, less than requested {self.decomposition_num} imfs")


            for i in range(n_imfs_to_keep):
                imf_col_name = f"{self.target_column}_IMF_{i + 1}"
                enhanced_df[imf_col_name] = imfs[i]

            final_features = [col for col in enhanced_df.columns
                              if col not in base_columns]

            print(f">>> EMD decomposition complete, generating {len(final_features)} Features")
            return enhanced_df, final_features, imfs

        except Exception as e:
            print(f"EMD decomposition failed: {e}")
            raise RuntimeError('EMD failed; refusing to use undecomposed inputs under an EMD label.') from e

    def decomposition(self, df, selected_features):
        """Unified Decomposition Interface"""
        if self.decomposition_method == 'memd':
            return self.memd_decomposition_optimized(df, selected_features)
        elif self.decomposition_method == 'emd':
            return self.emd_decomposition(df, selected_features)
        else:
            raise ValueError(f"Unsupported decomposition methods: {self.decomposition_method}")

    def process_all_data(self, root_path):
        """Process all data files"""
        processed_files = {}
        decomposition_info = {
            'method': self.decomposition_method,
            'gra_top_k': self.gra_top_k,
            'decomposition_num': self.decomposition_num,
            'target_column': self.target_column
        }


        train_file = os.path.join(root_path, 'data_train.csv')
        if os.path.exists(train_file):
            print(f">>> Feature selection by processing the training set...")
            df_train = pd.read_csv(train_file)


            self.selected_features, gra_scores = self.gray_relational_analysis(df_train, self.target_column)
            decomposition_info['gra_scores'] = gra_scores
            decomposition_info['selected_features'] = self.selected_features


            df_train_enhanced, self.final_features, imfs = self.decomposition(df_train, self.selected_features)
            decomposition_info['final_features'] = self.final_features
            decomposition_info['imf_count'] = len([f for f in self.final_features if 'IMF' in f])


            output_path = train_file.replace('.csv', f'_{self.decomposition_method}.csv')
            df_train_enhanced.to_csv(output_path, index=False)
            processed_files['train'] = output_path

            print(f">>> Training set processing completed: {output_path}")
            print(f">>> Final number of features: {len(self.final_features)}")


        file_types = ['test', 'val', 'pred']
        for file_type in file_types:
            file_path = os.path.join(root_path, f'data_{file_type}.csv')
            if os.path.exists(file_path):
                print(f">>> deal with {file_type} set...")
                df = pd.read_csv(file_path)

                df_enhanced, _, _ = self.decomposition(df, self.selected_features)

                output_path = file_path.replace('.csv', f'_{self.decomposition_method}.csv')
                df_enhanced.to_csv(output_path, index=False)
                processed_files[file_type] = output_path

                print(f">>> {file_type}Collection processing completed: {output_path}")

        return processed_files, self.final_features, decomposition_info
