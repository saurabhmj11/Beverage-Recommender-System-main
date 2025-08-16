import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from surprise import Reader, Dataset, SVD, NMF, accuracy, KNNBaseline
from surprise.model_selection import KFold, train_test_split, GridSearchCV, RandomizedSearchCV
from lightfm import LightFM
# Assuming lightfm_dataset_helper is installed and accessible
# from lightfm_dataset_helper.lightfm_dataset_helper import DatasetHelper
# For demonstration, let's mock DatasetHelper if it's not standard
try:
    from lightfm_dataset_helper.lightfm_dataset_helper import DatasetHelper
except ImportError:
    print("Warning: lightfm_dataset_helper not found. Mocking DatasetHelper.")
    # Mock implementation if the library isn't available
    class DatasetHelper:
        def __init__(self, users_dataframe, items_dataframe, interactions_dataframe,
                     item_id_column, items_feature_columns, user_id_column,
                     user_features_columns, interaction_column, clean_unknown_interactions=True):
            print("Mock DatasetHelper initialized.")
            self.users_dataframe = users_dataframe
            self.items_dataframe = items_dataframe
            self.interactions_dataframe = interactions_dataframe
            self.item_id_column = item_id_column
            self.items_feature_columns = items_feature_columns
            self.user_id_column = user_id_column
            self.user_features_columns = user_features_columns
            self.interaction_column = interaction_column
            self.clean_unknown_interactions = clean_unknown_interactions
            self.interactions = None
            self.weights = None
            self.user_features_list = None
            self.item_features_list = None

        def routine(self):
            print("Mock DatasetHelper routine started.")
            # Simplified data preparation for mock
            # This part would involve complex feature processing in the real library
            self.interactions = self.interactions_dataframe.values
            self.weights = np.ones(len(self.interactions_dataframe)) # Assuming all interactions have weight 1

            # Simulate creating feature lists (this is a major simplification)
            # In reality, this involves mapping, encoding, etc.
            self.user_features_list = []
            if self.user_features_columns:
                user_feat_df = self.users_dataframe[[self.user_id_column] + self.user_features_columns].drop_duplicates(subset=[self.user_id_column])
                # Example: if user_features_columns = ["Gender"]
                if "Gender" in user_feat_df.columns:
                    gender_map = {'Male': 1, 'Female': 2, 'unknown': 0}
                    user_feat_df['Gender'] = user_feat_df['Gender'].map(gender_map).fillna(0) # Map to numerical
                    # For LightFM, features are often expected as sparse matrices or lists of feature IDs.
                    # A very basic representation: list of numerical values for each user.
                    # This needs proper conversion to sparse for actual LightFM use.
                    # For this mock, we'll just create dummy lists.
                    # Real DatasetHelper handles this conversion to sparse matrices.
                    user_ids_in_df = user_feat_df[self.user_id_column].tolist()
                    # Create a mapping from user ID to feature index for sparse representation
                    user_id_to_index = {uid: i for i, uid in enumerate(user_ids_in_df)}

                    # Assuming user_features_list is a list of lists of feature indices for each user interaction.
                    # This is a very rough approximation.
                    # Let's simplify further: assume user_features_list is a list of user feature vectors.
                    # This still isn't how LightFM expects it typically (sparse matrices).
                    # For the purpose of THIS mock, we'll return empty lists and print a warning.
                    print("Mock DatasetHelper: User feature processing is highly simplified. Real implementation needed.")
                    # You'd typically get a sparse matrix from the helper.
                    # Example: scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=(n_users, n_features))
                    # For now, let's simulate the structure but not the content.
                    # self.user_features_list = [np.array([user_feat_df.loc[user_feat_df[self.user_id_column] == uid, col].iloc[0] for col in self.user_features_columns if col in user_feat_df.columns]) for uid in self.interactions_dataframe[self.user_id_column].unique()]

            self.item_features_list = []
            if self.items_feature_columns:
                item_feat_df = self.items_dataframe[[self.item_id_column] + self.items_feature_columns].drop_duplicates(subset=[self.item_id_column])
                # Similar simplification for item features
                print("Mock DatasetHelper: Item feature processing is highly simplified. Real implementation needed.")
                # self.item_features_list = [np.array([item_feat_df.loc[item_feat_df[self.item_id_column] == iid, col].iloc[0] for col in self.items_feature_columns if col in item_feat_df.columns]) for iid in self.interactions_dataframe[self.item_id_column].unique()]

            print("Mock DatasetHelper routine finished.")

import scipy.interpolate
from surprise import AlgoBase

# Global variables for loaded data
reader = None
data_train_surprise = None
data_val_surprise = None
trainset = None
valset = None
df_train_global = None
df_val_global = None
df_test_global = None
cleant_global = None
cleanv_global = None

def load_data():
    """Loads and preprocesses data once."""
    global reader, data_train_surprise, data_val_surprise, trainset, valset
    global df_train_global, df_val_global, df_test_global, cleant_global, cleanv_global

    print("LOADING IN DATA...")
    df_train_global = pd.read_csv('train.tsv', sep='\t', names=['RowID','BeerID','ReviewerID','BeerName','BeerType','rating'])
    df_val_global = pd.read_csv('val.tsv', sep='\t', names=['RowID','BeerID','ReviewerID', 'BeerName','BeerType','rating'])
    df_test_global = pd.read_csv('test.tsv', sep='\t', names=['RowID','BeerID','ReviewerID','BeerName','BeerType'])

    cleant_global = df_train_global.drop(['RowID','BeerName','BeerType'],axis=1)
    cleanv_global = df_val_global.drop(['RowID','BeerName','BeerType'],axis=1)

    reader = Reader(rating_scale=(0, 5))
    data_train_surprise = Dataset.load_from_df(cleant_global[['BeerID','ReviewerID', 'rating']], reader)
    data_val_surprise = Dataset.load_from_df(cleanv_global[['BeerID','ReviewerID', 'rating']], reader)

    trainset = data_train_surprise.build_full_trainset()
    # Split valset to have a test set for evaluation during tuning
    # If you want to evaluate on the whole val set for each fold of CV, this split isn't strictly needed for CV itself.
    # But it's good practice to have a distinct test set.
    # The original code: NA , valset = train_test_split(data_val_surprise, test_size=1.0)
    # This means 'valset' contains the entire validation dataset.
    _, valset = train_test_split(data_val_surprise, test_size=1.0)
    print("DATA LOADING COMPLETE.")

# --- Hyperparameter Tuning Functions (with optimizations) ---

def SVD_Search():
    print("SVD GRID SEARCH BEGIN....")
    param_grid = {'n_epochs': [10, 20, 30],
                  'lr_all': [0.002, 0.005, 0.01],
                  'reg_all': [0.4, 0.6, 0.8]}
    # Using RandomizedSearchCV for potentially faster exploration
    gs_svd = RandomizedSearchCV(SVD, param_grid, n_iter=10, cv=3, scoring='neg_mean_absolute_error', random_state=42)
    gs_svd.fit(data_train_surprise)
    print(f"SVD Best MAE: {gs_svd.best_score_:.4f}") # Note: scoring is neg_mae, so best_score_ is negative
    print(f"SVD Best Params: {gs_svd.best_params_}")
    return gs_svd.best_params_

def KNN_Search():
    print("KNN GRID SEARCH BEGIN....")
    param_grid = {'k': [20, 40, 60, 80],
                  'sim_options': [{'name': 'pearson', 'user_based': True},
                                  {'name': 'pearson', 'user_based': False},
                                  {'name': 'cosine', 'user_based': True},
                                  {'name': 'cosine', 'user_based': False}],
                  'bsl_options': [{'method': 'als'},
                                  {'method': 'sgd', 'learning_rate': 0.01, 'n_epochs': 10}]}
    # Reduced n_iter for speed
    gs_knn = RandomizedSearchCV(KNNBaseline, param_grid, n_iter=15, cv=3, scoring='neg_mean_absolute_error', random_state=42)
    gs_knn.fit(data_train_surprise)
    print(f"KNN Best MAE: {gs_knn.best_score_:.4f}")
    print(f"KNN Best Params: {gs_knn.best_params_}")
    return gs_knn.best_params_

def NMF_Search():
    print("NMF GRID SEARCH BEGIN....")
    param_grid = {'n_epochs': [20, 50, 80, 100],
                  'n_factors': [10, 20, 30, 40],
                  'biased': [True, False]}
    gs_nmf = RandomizedSearchCV(NMF, param_grid, n_iter=10, cv=3, scoring='neg_mean_absolute_error', random_state=42)
    gs_nmf.fit(data_train_surprise)
    print(f"NMF Best MAE: {gs_nmf.best_score_:.4f}")
    print(f"NMF Best Params: {gs_nmf.best_params_}")
    return gs_nmf.best_params_

# --- Basic Algorithms Ensemble ---

class HybridAlgorithm(AlgoBase):
    """A hybrid recommendation algorithm combining multiple algorithms."""
    def __init__(self, algorithms, weights):
        AlgoBase.__init__(self)
        self.algorithms = algorithms
        self.weights = weights
        # Ensure weights sum to 1 or are normalized
        if not np.isclose(sum(self.weights), 1.0):
            print("Warning: Weights do not sum to 1. Normalizing weights.")
            total_weight = sum(self.weights)
            self.weights = [w / total_weight for w in self.weights]

    def fit(self, trainset):
        AlgoBase.fit(self, trainset)
        for algorithm in self.algorithms:
            algorithm.fit(trainset)
        return self

    def estimate(self, u, i):
        sum_scores = 0
        # The original code had a check for tuple output, which predict() can return.
        # estimate() usually returns a single float. If it returns a tuple, it's likely (estimated_rating, details).
        for alg, weight in zip(self.algorithms, self.weights):
            try:
                estimation = alg.estimate(u, i)
                # Ensure estimation is a scalar, take the first element if it's a tuple
                if isinstance(estimation, tuple):
                    score = estimation[0]
                else:
                    score = estimation
                sum_scores += score * weight
            except Exception as e:
                print(f"Error estimating with {type(alg).__name__}: {e}")
                # Optionally handle error, e.g., skip this algorithm for this prediction
                pass
        return sum_scores

def Basic_Algos_Ensemble():
    print("STARTING BASIC ALGORITHMS...")

    # --- Load Best Parameters (example - you'd replace with actual results from searches) ---
    # For demonstration, I'll use some plausible best parameters.
    # In a real scenario, you'd call the search functions first or load saved best params.
    best_svd_params = {'n_epochs': 30, 'lr_all': 0.005, 'reg_all': 0.6}
    best_nmf_params = {'n_epochs': 80, 'n_factors': 20, 'biased': True}
    best_knn_params = {'k': 80, 'sim_options': {'name': 'pearson', 'user_based': False}, 'bsl_options': {'method': 'als'}}

    # --- Initialize and Fit Models ---
    svd = SVD(**best_svd_params)
    nmf = NMF(**best_nmf_params)
    knnb = KNNBaseline(**best_knn_params)

    print("Fitting SVD...")
    modelSVD = svd.fit(trainset)
    print("Fitting NMF...")
    modelNMF = nmf.fit(trainset)
    print("Fitting KNN...")
    modelKNN = knnb.fit(trainset)

    # --- Evaluate on Validation Set ---
    print("\nEvaluating on Validation Set:")
    predictionssvd = modelSVD.test(valset)
    print(f"SVD MAE on validation set: {accuracy.mae(predictionssvd, verbose=False):.4f}")

    predictionsnmf = modelNMF.test(valset)
    print(f"NMF MAE on validation set: {accuracy.mae(predictionsnmf, verbose=False):.4f}")

    predictionsknn = modelKNN.test(valset)
    print(f"KNN MAE on validation set: {accuracy.mae(predictionsknn, verbose=False):.4f}")

    # --- Predictions on Test Set and File Output ---
    print("\nSTARTING PREDICTION ON TEST SET")
    UID = df_test_global['ReviewerID'].values
    IID = df_test_global['BeerID'].values
    ROWIDS = df_test_global['RowID'].values

    # Use vectorized predict for efficiency
    print("Generating SVD predictions for test set...")
    SVD_preds_results = modelSVD.predict(UID, IID)
    SVD_est_ratings = [pred.est for pred in SVD_preds_results]
    with open('A3-1.tsv', 'w', newline='') as outf:
        for i in range(len(ROWIDS)):
            outf.write(f"{ROWIDS[i]}\t{SVD_est_ratings[i]:.4f}\n")
    print("A3-1 CREATED")

    print("Generating NMF predictions for test set...")
    NMF_preds_results = modelNMF.predict(UID, IID)
    NMF_est_ratings = [pred.est for pred in NMF_preds_results]
    with open('A3-2.tsv', 'w', newline='') as outf:
        for i in range(len(ROWIDS)):
            outf.write(f"{ROWIDS[i]}\t{NMF_est_ratings[i]:.4f}\n")
    print("A3-2 CREATED")

    print("Generating KNN predictions for test set...")
    KNN_preds_results = modelKNN.predict(UID, IID)
    KNN_est_ratings = [pred.est for pred in KNN_preds_results]
    with open('A3-3.tsv', 'w', newline='') as outf:
        for i in range(len(ROWIDS)):
            outf.write(f"{ROWIDS[i]}\t{KNN_est_ratings[i]:.4f}\n")
    print("A3-3 CREATED")

    # --- Ensemble Prediction ---
    print("\nSTARTING ENSEMBLE...")
    # Re-initialize algorithms for the ensemble to ensure clean state
    svdEns = SVD(**best_svd_params)
    nmfEns = NMF(**best_nmf_params)
    knnbEns = KNNBaseline(**best_knn_params)

    # Define weights - you might want to tune these too!
    # For now, using equal weights.
    base_models = [svdEns, nmfEns, knnbEns]
    weights = [0.33, 0.33, 0.33] # Or tune these weights

    Hybrid = HybridAlgorithm(base_models, weights)
    print("Fitting Hybrid Algorithm...")
    Hybrid.fit(trainset) # Fit the ensemble

    print("Generating Hybrid predictions for test set...")
    Hybrid_preds_results = Hybrid.predict(UID, IID)
    Hybrid_est_ratings = [pred.est for pred in Hybrid_preds_results]
    with open('A3-4.tsv', 'w', newline='') as outf:
        for i in range(len(ROWIDS)):
            outf.write(f"{ROWIDS[i]}\t{Hybrid_est_ratings[i]:.4f}\n")
    print("A3-4 CREATED")

    print("ALL BASIC ALGORITHMS AND ENSEMBLE DONE.")
    return modelSVD, modelNMF, modelKNN, Hybrid # Return fitted models for potential use

# --- Advanced Model (LightFM) ---

def Advanced_Model():
    print("\nADVANCED MODEL STARTING....")

    # Ensure data is loaded globally
    if df_train_global is None or df_test_global is None or cleant_global is None:
        raise RuntimeError("Data not loaded. Call load_data() first.")

    # --- Feature Preparation for LightFM ---
    # Merging train data with features for user and item features
    print("Preparing features for LightFM...")

    # User Features
    user_features_df = pd.read_csv("features.tsv", sep='\t',
                                  names=['RowID','BrewerID','ABV','DayofWeek','Month', 'DayofMonth','Year','TimeOfDay','Gender',
                                         'Birthday','Text','Lemmatized','POS_Tag'],
                                  usecols=['RowID', 'Gender']) # Only Gender for user features as per original code
    cleanup_nums = {"Gender": {"Male": 1, "Female": 2, "unknown": 0}}
    user_features_df = user_features_df.replace(cleanup_nums)

    # Merge user features with training data to get user_ids associated with features
    user_features_with_ids = pd.merge(user_features_df, df_train_global, on=["RowID"])
    user_features_with_ids = user_features_with_ids.drop_duplicates(subset=['ReviewerID']) # Get unique features per reviewer
    user_features_for_lf = user_features_with_ids[[ 'ReviewerID', 'Gender']] # Select relevant columns

    # Item Features
    item_features_df = pd.read_csv("features.tsv", sep='\t',
                                   names=['RowID','BrewerID','ABV','DayofWeek','Month', 'DayofMonth','Year','TimeOfDay','Gender',
                                          'Birthday','Text','Lemmatized','POS_Tag'],
                                   usecols=['RowID', 'BrewerID', 'ABV', 'BeerName', 'BeerType']) # Selected from original list

    # Merge item features with training data to get BeerIDs associated with features
    item_features_with_ids = pd.merge(item_features_df, df_train_global, on=["RowID"])
    item_features_with_ids = item_features_with_ids.drop_duplicates(subset=['BeerID']) # Get unique features per beer
    item_features_for_lf = item_features_with_ids[['BeerID', 'BrewerID', 'ABV', 'BeerName', 'BeerType']] # Select relevant columns

    # --- Dataset Helper for LightFM ---
    print("DATASET HELPER STARTING....")
    items_column = "BeerID"
    user_column = "ReviewerID"
    ratings_column = "rating"
    items_feature_columns = ["BrewerID", "ABV", "BeerName", "BeerType"]
    user_features_columns = ["Gender"]

    # Ensure dataframes for DatasetHelper have unique IDs and corresponding features
    # The helper will map these to internal integer IDs.

    try:
        dataset_helper_instance = DatasetHelper(
            users_dataframe=user_features_for_lf,
            items_dataframe=item_features_for_lf,
            interactions_dataframe=cleant_global, # Use the cleaned training data for interactions
            item_id_column=items_column,
            items_feature_columns=items_feature_columns,
            user_id_column=user_column,
            user_features_columns=user_features_columns,
            interaction_column=ratings_column,
            clean_unknown_interactions=True, # Be mindful if your data has unknown user/item IDs not in feature sets
        )
        dataset_helper_instance.routine()
        print("DatasetHelper processed successfully.")
    except Exception as e:
        print(f"Error during DatasetHelper initialization or routine: {e}")
        print("Proceeding with LightFM without explicit features if helper failed.")
        # Fallback: If helper fails, try to build LightFM model without features
        # This will result in a pure collaborative filtering model within LightFM.
        dataset_helper_instance = None # Indicate failure

    # --- LightFM Model Training ---
    print("CREATING AND TRAINING LIGHTFM MODEL....")
    # Parameters - consider tuning these!
    # 'loss' can be 'warp', 'logistic', 'bpr'
    # 'k' is number of negative samples for WARP loss
    model_lf = LightFM(no_components=32, loss="warp", k=15, learning_rate=0.05, user_alpha=0.0001, item_alpha=0.0001)

    interactions = None
    weights = None
    user_features = None
    item_features = None

    if dataset_helper_instance:
        interactions = dataset_helper_instance.interactions
        weights = dataset_helper_instance.weights
        user_features = dataset_helper_instance.user_features_list
        item_features = dataset_helper_instance.item_features_list
        print(f"Using {len(dataset_helper_instance.user_features)} users and {len(dataset_helper_instance.item_features)} items with features.")
    else:
        print("Warning: Proceeding with LightFM without user/item features.")
        # Fallback: If DatasetHelper failed, prepare interactions from cleant_global directly.
        # This makes it a collaborative filtering model without explicit features.
        # You'll need to create a mapping from your original UserID/BeerID to integer indices for LightFM.
        # This is a complex step and might require a separate data structure.
        # For simplicity in this example, if helper fails, we'll skip LightFM training.
        print("Skipping LightFM training due to DatasetHelper failure.")
        return None # Return None if advanced model couldn't be built


    try:
        model_lf.fit(
            interactions=interactions,
            sample_weight=weights,
            user_features=user_features,
            item_features=item_features,
            verbose=True,
            epochs=15, # Increased epochs slightly
            num_threads=4 # Adjust based on your CPU cores
        )
        print("LightFM Model trained.")
    except Exception as e:
        print(f"Error during LightFM model fitting: {e}")
        print("Skipping LightFM prediction.")
        return None

    # --- Making Predictions on Test Set ---
    print("\nMaking predictions on TEST set with LightFM...")

    # Need to map original UserIDs and BeerIDs to the integer IDs used by LightFM
    # DatasetHelper should provide these mappings.
    if not hasattr(dataset_helper_instance, 'user_mapping') or not hasattr(dataset_helper_instance, 'item_mapping'):
        print("Error: User/Item mappings not found in DatasetHelper. Cannot predict.")
        return None

    # Get mappings
    user_id_to_idx = dataset_helper_instance.user_mapping
    item_id_to_idx = dataset_helper_instance.item_mapping

    # Prepare test data for prediction
    df_test_processed = df_test_global.copy()
    # Filter out users/items in test set that were not in training set (if clean_unknown_interactions=True was used)
    # This is crucial for prediction.
    df_test_processed = df_test_processed[
        df_test_processed['ReviewerID'].isin(user_id_to_idx.keys()) &
        df_test_processed['BeerID'].isin(item_id_to_idx.keys())
    ]

    if df_test_processed.empty:
        print("No valid test cases found after filtering based on training data. Skipping LightFM predictions.")
        return None

    usertest_mapped = df_test_processed['ReviewerID'].map(user_id_to_idx).values
    itemtest_mapped = df_test_processed['BeerID'].map(item_id_to_idx).values
    RowID_test = df_test_processed['RowID'].values # Use RowID from filtered data

    # Predict raw scores first
    print("Generating raw LightFM predictions for test set...")
    predictionstest_raw = model_lf.predict(user_ids=usertest_mapped, item_ids=itemtest_mapped)

    # --- Calibrating LightFM Predictions ---
    # To convert LightFM's output (which is often for implicit feedback) to explicit ratings,
    # we can use the training data to build a mapping.

    # Making predictions on training data to build calibration function
    print("Generating raw LightFM predictions for training set for calibration...")
    usertrain_mapped = df_train_global['ReviewerID'].map(user_id_to_idx).values
    itemtrain_mapped = df_train_global['BeerID'].map(item_id_to_idx).values
    trainRatings_actual = df_train_global['rating'].values

    # Filter training data for users/items present in the mapped data
    valid_train_indices = df_train_global['ReviewerID'].isin(user_id_to_idx.keys()) & \
                          df_train_global['BeerID'].isin(item_id_to_idx.keys())
    usertrain_mapped_filtered = usertrain_mapped[valid_train_indices]
    itemtrain_mapped_filtered = itemtrain_mapped[valid_train_indices]
    trainRatings_actual_filtered = trainRatings_actual[valid_train_indices]

    if len(usertrain_mapped_filtered) == 0:
        print("No valid training data for calibration. Skipping LightFM prediction calibration.")
        return None

    predictionstrain_raw = model_lf.predict(
        user_ids=usertrain_mapped_filtered,
        item_ids=itemtrain_mapped_filtered
    )

    # Ensure predictionstrain_raw and trainRatings_actual_filtered are aligned and valid
    # (This assumes they are already aligned by the mapping process)

    # Create interpolation function
    # Handle potential issues with `predictionstrain_raw` having duplicate or out-of-order values
    # Using `unique` and `sort` for robustness
    unique_preds_train, unique_indices = np.unique(predictionstrain_raw, return_index=True)
    corresponding_ratings = trainRatings_actual_filtered[unique_indices]

    # Sort by prediction values to ensure monotonic increasing for interp1d
    sort_order = np.argsort(unique_preds_train)
    unique_preds_train = unique_preds_train[sort_order]
    corresponding_ratings = corresponding_ratings[sort_order]

    # Handle cases where unique_preds_train might still have duplicates after filtering (unlikely but safe)
    if len(unique_preds_train) > 1:
        y_interp = scipy.interpolate.interp1d(unique_preds_train, corresponding_ratings, fill_value="extrapolate")
        min_pred_train = unique_preds_train.min()
        max_pred_train = unique_preds_train.max()
    else:
        # If only one unique prediction value, create a dummy function
        print("Warning: Only one unique prediction value in training data. Calibration might be inaccurate.")
        # Create a function that returns the single rating value if prediction is close to it, else average rating
        avg_rating = np.mean(trainRatings_actual_filtered)
        def dummy_interp(pred_val):
            if np.isclose(pred_val, unique_preds_train[0]):
                return corresponding_ratings[0]
            else:
                return avg_rating
        y_interp = dummy_interp
        min_pred_train = unique_preds_train[0] # Set bounds to the single value
        max_pred_train = unique_preds_train[0]


    print("CONVERTING RAW LIGHTFM SCORES TO EXPLICIT RATINGS....")
    preds_calibrated = []
    # Clamp predictions to the range of training predictions for interpolation
    predictionstest_clamped = np.clip(predictionstest_raw, min_pred_train, max_pred_train)

    for pred_val in predictionstest_clamped:
        try:
            calibrated_rating = y_interp(pred_val)
            # Ensure the final rating is within the expected scale (0-5)
            calibrated_rating = np.clip(calibrated_rating, 0, 5)
            preds_calibrated.append(calibrated_rating)
        except ValueError as ve:
            print(f"ValueError during interpolation for prediction {pred_val}: {ve}")
            preds_calibrated.append(3.0) # Fallback to a neutral rating
        except Exception as e:
            print(f"An unexpected error occurred during interpolation for prediction {pred_val}: {e}")
            preds_calibrated.append(3.0) # Fallback

    # Write predictions to file
    with open('A3-5.tsv', 'w', newline='') as outf:
        for i in range(len(RowID_test)):
            outf.write(f"{RowID_test[i]}\t{preds_calibrated[i]:.4f}\n")
    print("A3-5 CREATED")
    print("ADVANCED MODEL FINISHED")
    return model_lf # Return the trained LightFM model

# --- Main Execution ---
if __name__ == "__main__":
    load_data()

    # --- Hyperparameter Tuning Section ---
    # Set sweep to True to run grid searches. This will take a long time.
    # For faster execution, keep sweep as False and use pre-determined best parameters.
    sweep = False

    if sweep:
        print("\n--- Starting Hyperparameter Sweeps ---")
        best_svd = SVD_Search()
        best_knn = KNN_Search()
        best_nmf = NMF_Search()
        # You might want to save these parameters to a file for later use.
        print("\n--- Hyperparameter Sweeps Complete ---")
    else:
        # If not sweeping, ensure you have some reasonable default or pre-tuned parameters.
        # The Basic_Algos_Ensemble function has hardcoded examples,
        # but it's better to load them from a file if saved from a previous sweep.
        print("\nSkipping hyperparameter sweeps. Using default/example best parameters for basic algorithms.")

    # --- Model Execution Section ---
    print("\n--- Running Recommendation Models ---")
    # Run basic algorithms and ensemble
    fitted_models = Basic_Algos_Ensemble() # This function now handles fitting and prediction

    # Run advanced model
    fitted_lf_model = Advanced_Model()

    print("\n--- All Recommendation Tasks Completed ---")

    # Optional: Evaluate models more formally on the validation set if needed
    # e.g., compare MAE of SVD, NMF, KNN, Hybrid.
    # LightFM is harder to directly compare MAE without careful calibration.