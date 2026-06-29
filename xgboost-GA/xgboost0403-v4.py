import pandas as pd
import numpy as np
import re
import os
from tqdm import tqdm
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
# from scipy.stats import uniform, randint # Removed as not directly used after adding RandomizedSearchCV definition
from deap import base, creator, tools, algorithms
import random
import matplotlib.pyplot as plt
import json
import joblib
from pathlib import Path
from joblib import Parallel, delayed
from functools import lru_cache
import warnings
import time
# from datetime import timedelta # Removed as not used

warnings.filterwarnings('ignore')

# ------------------------- 初始化目录 -------------------------
# Use uppercase for constants as per PEP 8 convention
MODEL_CACHE_DIR = Path("model_cache")
RESULTS_CACHE_DIR = Path("results_cache")
PREDICTIONS_DIR = Path("predictions")

# Create directories at the start
MODEL_CACHE_DIR.mkdir(exist_ok=True)
RESULTS_CACHE_DIR.mkdir(exist_ok=True)
PREDICTIONS_DIR.mkdir(exist_ok=True)

# ------------------------- 缓存管理函数 -------------------------
def save_cache(data, cache_type, target_name=None):
    """
    保存模型或结果缓存。

    Args:
        data: 要缓存的数据（模型字典或结果DataFrame）。
        cache_type (str): 缓存类型 ('model' 或 'results')。
        target_name (str, optional): 目标名称（例如 'power' 或 'thrust'），仅当 cache_type='model' 时需要。
    """
    if cache_type == "model":
        if target_name is None:
            raise ValueError("保存模型缓存时必须提供 target_name。")
        cache_dir = MODEL_CACHE_DIR / target_name
        cache_dir.mkdir(exist_ok=True) # Ensure target-specific model dir exists
        try:
            joblib.dump(data['models'], cache_dir / "models.pkl")
            metadata = {
                'features': data['features'],
                'targets': data['targets'],
                'data_stats': {
                    # Ensure numpy arrays are converted to lists for JSON serialization
                    'existing_TSRs': data.get('existing_TSRs', np.array([])).tolist(),
                    'existing_Ls': data.get('existing_Ls', np.array([])).tolist()
                }
            }
            with open(cache_dir / "metadata.json", 'w') as f:
                json.dump(metadata, f, indent=4) # Add indent for readability
        except Exception as e:
            print(f"错误：无法保存模型缓存 {target_name}: {e}")

    elif cache_type == "results":
        cache_file = RESULTS_CACHE_DIR / "optimization_results.csv"
        try:
            data.to_csv(cache_file, index=False)
        except Exception as e:
            print(f"错误：无法保存结果缓存: {e}")
    else:
        print(f"错误：未知的缓存类型 '{cache_type}'")

def load_cache(cache_type, target_name=None):
    """
    加载缓存数据。

    Args:
        cache_type (str): 缓存类型 ('model' 或 'results')。
        target_name (str, optional): 目标名称，仅当 cache_type='model' 时需要。

    Returns:
        dict or pd.DataFrame or None: 加载的数据，如果缓存不存在或加载失败则返回 None。
    """
    if cache_type == "model":
        if target_name is None:
            print("警告：加载模型缓存时未提供 target_name。")
            return None
        model_dir = MODEL_CACHE_DIR / target_name
        model_file = model_dir / "models.pkl"
        metadata_file = model_dir / "metadata.json"

        if not model_file.exists() or not metadata_file.exists():
            return None
        try:
            models = joblib.load(model_file)
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            # Convert lists back to numpy arrays if needed upon loading
            existing_TSRs = np.array(metadata.get('data_stats', {}).get('existing_TSRs', []))
            existing_Ls = np.array(metadata.get('data_stats', {}).get('existing_Ls', []))
            return {
                'models': models,
                'features': metadata['features'],
                'targets': metadata['targets'],
                'existing_TSRs': existing_TSRs,
                'existing_Ls': existing_Ls
            }
        except FileNotFoundError:
             return None # Explicitly handle file not found during loading
        except Exception as e:
            print(f"警告：加载模型缓存 {target_name} 失败: {e}。将重新训练。")
            return None

    elif cache_type == "results":
        result_file = RESULTS_CACHE_DIR / "optimization_results.csv"
        if not result_file.exists():
            return None
        try:
            return pd.read_csv(result_file)
        except Exception as e:
            print(f"警告：加载结果缓存失败: {e}。将重新运行优化。")
            return None
    else:
        print(f"错误：未知的缓存类型 '{cache_type}'")
        return None

# ------------------------- 数据加载函数 -------------------------
def parse_filename(filename):
    """从文件名解析 L, TSR 和 Turbine No."""
    # Improved regex to handle potential variations slightly better
    # Assumes L and TSR are floats, T is integer 1 or 2
    pattern = r'.*L([0-9.]+)[_-]?TSR([0-9.]+)[._-]?T([12])'
    match = re.match(pattern, filename, re.IGNORECASE) # Ignore case for T
    if match:
        try:
            return {
                'spacing_ratio': float(match.group(1)),
                'tsr': float(match.group(2)),
                'turbine_no': int(match.group(3))
            }
        except ValueError:
            # Handle cases where conversion fails
            print(f"警告：无法从文件名解析数值 {filename}")
            return None
    return None

def load_dataset(base_dir, target='Power', expected_len=4236):
    """
    从指定目录加载数据集。

    Args:
        base_dir (str or Path): 包含 CSV 文件的目录。
        target (str): 要提取的目标列名 ('Power' 或 'Thrust')。
        expected_len (int): 每个文件预期的数据点数量。

    Returns:
        pd.DataFrame: 加载和处理后的数据集。
    """
    data_records = []
    base_path = Path(base_dir) # Ensure base_dir is a Path object
    
    # Use Path.glob for potentially cleaner file searching
    file_list = list(base_path.glob('*.csv'))
    
    if not file_list:
        print(f"警告：在目录 {base_dir} 中未找到 .csv 文件。")
        return pd.DataFrame() # Return empty DataFrame

    for file_path in tqdm(file_list, desc=f"加载 {target} 数据"):
        filename = file_path.name
        file_info = parse_filename(filename)
        if not file_info:
            print(f"跳过文件（无法解析名称）：{filename}")
            continue

        try:
            df = pd.read_csv(file_path)
            
            # Check if target column exists
            if target not in df.columns:
                print(f"警告：文件 {filename} 中缺少目标列 '{target}'。跳过。")
                continue
                
            # Handle potential infinities and NaNs before checking length
            target_data = df[target].replace([np.inf, -np.inf], np.nan).ffill().bfill().values # ffill then bfill for robustness

            # Check length *after* processing NaNs
            if len(target_data) != expected_len:
                print(f"警告：文件 {filename} 的数据长度 ({len(target_data)}) 与预期 ({expected_len}) 不符。跳过。")
                continue
            
            # Check if any NaNs remain after filling (shouldn't happen with ffill().bfill() unless all are NaN)
            if np.isnan(target_data).any():
                 print(f"警告：文件 {filename} 的目标列 '{target}' 在填充后仍包含 NaN 值。跳过。")
                 continue

            # Use 0-based indexing for time features for consistency
            time_features = {f"t_{i}": val for i, val in enumerate(target_data)}
            record = {
                '间距比': file_info['spacing_ratio'],
                '叶速比': file_info['tsr'],
                '叶轮编号': file_info['turbine_no'],
                **time_features
            }
            data_records.append(record)

        except pd.errors.EmptyDataError:
             print(f"警告：文件 {filename} 为空。跳过。")
        except Exception as e:
            # Catch more specific errors if possible, but keep a general catch-all
            print(f"文件处理错误 {filename}: {str(e)}")

    # Create DataFrame once from the list of records for efficiency
    if not data_records:
         print(f"警告：未能成功加载任何 {target} 数据。")
         return pd.DataFrame()
         
    dataset = pd.DataFrame(data_records)
    return dataset

# ------------------------- 模型训练函数 -------------------------
def train_model_with_cache(df, target_name):
    """
    使用缓存训练 XGBoost 模型，为每个时间步训练一个模型。
    包含基本的训练时间估计和进度显示。

    Args:
        df (pd.DataFrame): 包含特征和时间序列目标的训练数据。
        target_name (str): 目标变量的名称（例如 'power', 'thrust'）。

    Returns:
        tuple: (models, targets, features, existing_TSRs, existing_Ls)
               models (dict): 包含每个时间步模型的字典。
               targets (list): 有效的目标列名列表。
               features (list): 用于训练的特征列名列表。
               existing_TSRs (np.array): 数据中存在的唯一 TSR 值。
               existing_Ls (np.array): 数据中存在的唯一 L 值。
    """
    cached = load_cache("model", target_name)
    if cached:
        print(f"加载缓存的 {target_name} 模型")
        # Ensure arrays are returned
        cached['existing_TSRs'] = np.array(cached.get('existing_TSRs', []))
        cached['existing_Ls'] = np.array(cached.get('existing_Ls', []))
        return (cached['models'], cached['targets'],
                cached['features'], cached['existing_TSRs'],
                cached['existing_Ls'])

    print(f"训练新的 {target_name} 模型...")
    start_time = time.time()

    df_eng = df.copy()
    # Feature Engineering
    df_eng['L_x_TSR'] = df_eng['间距比'] * df_eng['叶速比']
    df_eng['TSR_sq'] = df_eng['叶速比'] ** 2
    # Ensure '叶轮编号' is included if it varies and is relevant
    feature_cols = ['间距比', '叶速比', '叶轮编号', 'L_x_TSR', 'TSR_sq']

    target_cols = [col for col in df.columns if col.startswith('t_')]
    
    # Filter out target columns that might have NaNs after loading/processing
    valid_targets = [col for col in target_cols if df_eng[col].notnull().all()]
    if len(valid_targets) < len(target_cols):
        print(f"警告：移除了 {len(target_cols) - len(valid_targets)} 个包含 NaN 值的目标列。")
    
    if not valid_targets:
        print(f"错误：没有有效的目标列可用于训练 {target_name} 模型。")
        # Return empty structures or raise an error
        return {}, [], feature_cols, np.array([]), np.array([])


    # --- XGBoost Hyperparameter Tuning Setup ---
    # Define parameter distribution for RandomizedSearchCV
    # These ranges are examples; adjust based on experience or preliminary runs
    param_dist = {
        'n_estimators': [100, 200, 300, 400], # Example discrete values
        'learning_rate': [0.01, 0.05, 0.1, 0.2], # Example discrete values
        'max_depth': [3, 5, 7, 9],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.01, 0.1],
        'reg_lambda': [1, 0.1, 0.01]
    }

    # Initialize base XGBoost model
    xgb_base = XGBRegressor(objective='reg:squarederror', n_jobs=1, random_state=42) # n_jobs=1 inside CV for better control

    # Setup RandomizedSearchCV
    # n_iter: Number of parameter settings sampled. Higher is better but slower.
    # cv: Number of cross-validation folds.
    # n_jobs: Parallel jobs for CV. -1 uses all cores.
    # random_state: For reproducibility of the search.
    search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_dist,
        n_iter=20,  # Adjust based on available time/resources (e.g., 10-50)
        cv=3,       # Adjust based on data size (e.g., 3-5)
        scoring='neg_mean_squared_error', # Or 'r2' etc.
        n_jobs=-1,  # Use parallel processing for the search itself
        random_state=42,
        verbose=0 # Set to 1 or higher for more search output
    )
    # --- End Hyperparameter Tuning Setup ---


    # Estimate training time (very rough)
    # Consider time per search iteration * number of targets
    # This estimate is highly dependent on data size, CV folds, n_iter, and hardware.
    n_models = len(valid_targets)
    # Rough estimate: (seconds per iter * n_iter * cv_folds + final fit) * n_models
    # Let's use a simpler placeholder based on observed time or a guess
    # Example: 10 seconds per model *with* hyperparameter search
    estimated_time_per_model_s = 15 # Adjust this based on initial runs
    estimated_total_time_s = n_models * estimated_time_per_model_s


    models = {}
    X = df_eng[feature_cols]

    # Use tqdm for progress bar over target training
    with tqdm(total=len(valid_targets), desc=f"训练 {target_name} 模型", unit="模型") as pbar:
        for i, target in enumerate(valid_targets):
            current_loop_start_time = time.time()
            y = df_eng[target]

            # Perform Randomized Search CV for each target
            try:
                search.fit(X, y)
                # print(f"Target {target}: Best Params: {search.best_params_}") # Optional: print best params found
                # Train final model using best parameters found
                best_model = XGBRegressor(objective='reg:squarederror', **search.best_params_, n_jobs=1, random_state=42)
                best_model.fit(X, y)
                models[target] = best_model
            except Exception as e:
                 print(f"错误：训练目标 {target} 时出错: {e}. 跳过此目标。")
                 # Optionally remove target from valid_targets if it fails consistently
                 continue # Skip to next target


            # --- Update Progress Bar ---
            elapsed_total = time.time() - start_time
            # Estimate remaining time based on average time per *completed* model
            if i > 0:
                avg_time_per_model = elapsed_total / i
                remaining_models = len(valid_targets) - (i + 1)
                estimated_remaining_s = avg_time_per_model * remaining_models
                remaining_formatted = time.strftime("%H:%M:%S", time.gmtime(estimated_remaining_s))
            else: # First iteration
                 remaining_formatted = time.strftime("%H:%M:%S", time.gmtime(estimated_total_time_s)) # Use initial estimate


            pbar.set_postfix({
                '已完成': f"{i+1}/{len(valid_targets)}",
                '剩余预估': remaining_formatted
                # '总预估': time.strftime("%H:%M:%S", time.gmtime(estimated_total_time_s)) # Optional: show total estimate
            })
            pbar.update(1)
            # --- End Progress Bar Update ---


    total_training_time = time.time() - start_time
    print(f"\n{target_name} 模型训练完成。总耗时: {time.strftime('%H:%M:%S', time.gmtime(total_training_time))}")

    # Extract unique L and TSR values *after* successful training
    existing_TSRs = np.unique(df_eng['叶速比'])
    existing_Ls = np.unique(df_eng['间距比'])

    # Save to cache only if models were actually trained
    if models:
        save_cache({
            'models': models,
            'features': feature_cols,
            'targets': list(models.keys()), # Save only the targets for which models were successfully trained
            'existing_TSRs': existing_TSRs,
            'existing_Ls': existing_Ls
        }, "model", target_name)
    else:
        print(f"警告：未能训练任何 {target_name} 模型，缓存未保存。")


    return models, list(models.keys()), feature_cols, existing_TSRs, existing_Ls

# ------------------------- 并行预测函数 -------------------------
# Helper function to build the feature DataFrame for prediction
# Ensures column order matches training features
def build_feature_df(L, TSR, features):
    """构建用于预测的特征 DataFrame。"""
    data = {
        '间距比': L,
        '叶速比': TSR,
        '叶轮编号': 1,  # Assuming Turbine 1 for prediction, adjust if needed
        'L_x_TSR': L * TSR,
        'TSR_sq': TSR ** 2
    }
    # Create DataFrame with columns in the correct order
    return pd.DataFrame([data], columns=features)

# Parallel prediction function remains largely the same
# Consider backend='loky' if XGBoost prediction is CPU intensive and doesn't release GIL well
def parallel_predict(models_dict, X_pred):
    """并行化预测并计算均值。"""
    if not models_dict: # Handle case where no models are available
        return np.nan # Or raise an error

    predictions = Parallel(n_jobs=-1, backend='threading')( # threading is often fine for predict
        delayed(model.predict)(X_pred) for model in models_dict.values()
    )
    # predictions will be a list of arrays (usually shape (1,)), flatten and mean
    return np.mean([p[0] for p in predictions if p is not None])


@lru_cache(maxsize=2048) # Increased cache size for potentially many GA evaluations
def cached_prediction(L, TSR, model_type, models_dict, features):
    """
    带缓存的预测函数。

    Args:
        L (float): 间距比.
        TSR (float): 叶速比.
        model_type (str): 'power' 或 'thrust' (用于缓存键，实际未使用).
        models_dict (dict): 包含特定目标（功率或推力）模型的字典。
        features (list): 特征名称列表。

    Returns:
        float: 平均预测值。
    """
    # Ensure L and TSR are rounded slightly to improve cache hits for near-identical floats
    # Adjust precision as needed
    L_rounded = round(L, 6)
    TSR_rounded = round(TSR, 6)
    
    # The model_type argument isn't strictly needed if models_dict is passed correctly,
    # but it helps make the cache key more specific if this function were ever called
    # in a way where the same L/TSR needed different model sets.
    # We pass tuple(features) to make it hashable for the cache key.
    
    # The cache key will implicitly be (L_rounded, TSR_rounded, model_type, id(models_dict), tuple(features))
    # Using id(models_dict) ensures cache invalidation if model dicts change,
    # though lru_cache primarily works on arguments directly.
    # Let's simplify the cached function signature if model_type isn't strictly needed for dispatching *within* this func.
    # The primary variance comes from L, TSR, and which model dict is used.

    # Reworking cache to depend only on inputs determining the result: L, TSR, features, and implicitly the models via their results.
    # We need a way to make the cache sensitive to the *content* of models_dict if it changes between runs,
    # but id() is unreliable across sessions. A hash of model state could work but is complex.
    # The current approach relies on the caller passing the correct models_dict for power/thrust.
    # The lru_cache will cache based on (L_rounded, TSR_rounded, model_type, models_dict_tuple, tuple(features))
    # where models_dict_tuple is a hashable representation if possible, or relies on object identity.
    # For simplicity, let's assume models_dict is stable within an optimization run.

    X_pred = build_feature_df(L_rounded, TSR_rounded, features)
    # Pass the actual dictionary of models
    return parallel_predict(models_dict, X_pred)


# ------------------------- 优化函数 (DEAP) -------------------------
# Global DEAP setup to avoid recreation if possible, but needs care with fitness definitions
# It's often safer to set up DEAP within the specific optimization context (single vs multi)

def setup_deap_multi_objective():
    """初始化 DEAP 多目标优化环境 (NSGA-II)。"""
    # Clear existing creators if redefining
    if hasattr(creator, "FitnessMulti"):
        del creator.FitnessMulti
    if hasattr(creator, "Individual"):
        del creator.Individual

    creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))  # Maximize Power, Minimize Thrust
    creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()
    # Define bounds for L and TSR - adjust as needed
    L_MIN, L_MAX = 0.01, 0.20
    TSR_MIN, TSR_MAX = 3.0, 11.0
    toolbox.register("attr_L", random.uniform, L_MIN, L_MAX)
    toolbox.register("attr_TSR", random.uniform, TSR_MIN, TSR_MAX)
    # Individual consists of [L, TSR]
    toolbox.register("individual", tools.initCycle, creator.Individual,
                    (toolbox.attr_L, toolbox.attr_TSR), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Define genetic operators
    toolbox.register("mate", tools.cxBlend, alpha=0.5) # Blend crossover good for continuous vars
    # Gaussian mutation: mu=mean, sigma=std dev, indpb=prob of mutating each attribute
    toolbox.register("mutate", tools.mutGaussian, mu=[0, 0], sigma=[(L_MAX-L_MIN)*0.1, (TSR_MAX-TSR_MIN)*0.1], indpb=0.2)
    toolbox.register("select", tools.selNSGA2) # NSGA-II selection

    return toolbox

def setup_deap_single_objective(tsr_range):
    """初始化 DEAP 单目标优化环境 (区间优化)。"""
     # Clear existing creators if redefining
    if hasattr(creator, "FitnessMax"):
        del creator.FitnessMax
    if hasattr(creator, "Individual"):
        del creator.Individual # Need to redefine Individual for single objective

    creator.create("FitnessMax", base.Fitness, weights=(1.0,)) # Maximize Power/Thrust ratio
    # Individual now only contains L for this specific optimization setup
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    L_MIN, L_MAX = 0.01, 0.20
    toolbox.register("attr_L", random.uniform, L_MIN, L_MAX)
    # Individual consists of [L]
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_L, n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Define genetic operators for L only
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=(L_MAX-L_MIN)*0.1, indpb=0.2) # Mutate only L
    toolbox.register("select", tools.selTournament, tournsize=3) # Tournament selection common for single obj

    return toolbox


# Note: evaluate_multi now takes models and features explicitly
def evaluate_multi(individual, power_models_dict, thrust_models_dict, features):
    """并行化多目标评估函数 (用于 NSGA-II)。"""
    L, TSR = individual[0], individual[1] # Individual is [L, TSR]

    # Use cached prediction
    # Pass the specific model dictionaries
    power = cached_prediction(L, TSR, 'power', power_models_dict, features)
    thrust = cached_prediction(L, TSR, 'thrust', thrust_models_dict, features)

    # Handle potential NaN predictions (e.g., if parallel_predict returned NaN)
    if np.isnan(power) or np.isnan(thrust):
        # Return worst possible fitness to penalize invalid solutions
        # Adjust these values based on expected ranges
        return (-float('inf'), float('inf')) # Worst power, worst (highest) thrust

    return (power, thrust)


# Note: evaluate_single now takes models, features, and tsr_range explicitly
def evaluate_single(individual, power_models_dict, thrust_models_dict, features, tsr_range):
    """单目标评估函数 (用于区间优化 - 最大化 Power/Thrust)。"""
    L = individual[0] # Individual is just [L]
    # Sample TSR within the specified range for evaluation robustness
    # Consider multiple samples or a fixed point (like midpoint) if preferred
    tsr = random.uniform(tsr_range[0], tsr_range[1])

    # Use cached prediction
    power = cached_prediction(L, tsr, 'power', power_models_dict, features)
    thrust = cached_prediction(L, tsr, 'thrust', thrust_models_dict, features)

    # Handle NaN and division by zero/small number
    if np.isnan(power) or np.isnan(thrust) or thrust <= 1e-9:
         return (-float('inf'),) # Return worst fitness (negative infinity for maximization)

    # Objective: Maximize Power / Thrust ratio
    return (power / thrust,)


# ------------------------- 主程序 -------------------------
def main():
    # Data directory - Make sure this path is correct
    # Using raw string literal r"..." is good practice for Windows paths
    data_dir = r"c:\Users\admin\Desktop\串列优化\xgboost-GA"
    if not Path(data_dir).exists():
        print(f"错误：数据目录不存在: {data_dir}")
        return # Exit if data directory is not found

    # --- Configuration ---
    # Consider making these configurable parameters
    EXPECTED_DATA_LEN = 4236
    GA_POP_SIZE_SINGLE = 50
    GA_NGEN_SINGLE = 30
    GA_CXPB_SINGLE = 0.7
    GA_MUTPB_SINGLE = 0.3

    GA_POP_SIZE_MULTI = 100
    GA_MU_MULTI = 100 # Number of individuals to select for the next generation
    GA_LAMBDA_MULTI = 100 # Number of children to produce at each generation (mu + lambda often used)
    GA_NGEN_MULTI = 50
    GA_CXPB_MULTI = 0.7
    GA_MUTPB_MULTI = 0.3
    # --- End Configuration ---


    print("--- 风力涡轮机优化 ---")

    # 1. 尝试加载缓存的优化结果
    print("\n[1/5] 检查缓存的优化结果...")
    cached_results = load_cache("results")
    if cached_results is not None:
        print("成功加载缓存的优化结果。")
        print(cached_results)
        # Optionally plot cached Pareto front here if needed
        # plot_pareto_from_df(cached_results)
        return # Exit if results are cached

    # 2. 加载数据
    print("\n[2/5] 加载数据集...")
    power_df = load_dataset(data_dir, 'Power', expected_len=EXPECTED_DATA_LEN)
    thrust_df = load_dataset(data_dir, 'Thrust', expected_len=EXPECTED_DATA_LEN)

    if power_df.empty or thrust_df.empty:
        print("错误：未能加载足够的数据进行训练。请检查数据文件和路径。")
        return

     # 3. 训练或加载模型
    print("\n[3/5] 训练/加载预测模型...")
    # Train Power Model
    power_models, power_targets, features, _, _ = \
        train_model_with_cache(power_df, "power")

    # Train Thrust Model
    thrust_models, thrust_targets, _, _, _ = \
        train_model_with_cache(thrust_df, "thrust")

    # Check if models were loaded/trained successfully
    if not power_models or not thrust_models:
        print("错误：未能成功训练或加载所有必要的模型。无法继续优化。")
        return

    print(f"模型训练/加载完成。使用的特征: {features}")
    print(f"功率模型数量: {len(power_models)}, 推力模型数量: {len(thrust_models)}")

    # --- 创建手动缓存字典 ---
    # 这个字典将在 main 函数的作用域内用于缓存预测结果
    prediction_cache = {}
    # 将 features 列表转换为元组一次，以便用作缓存键的一部分
    features_tuple_const = tuple(features)


    # --- 定义手动缓存的预测函数 ---
    # 这个函数仍然是闭包，可以访问 power_models 和 thrust_models
    def get_prediction_manual_cache(L, TSR, model_type):
        """
        使用 main 作用域内的手动字典进行缓存的预测函数。
        """
        # 对输入进行舍入以提高缓存命中率
        L_rounded = round(L, 6)
        TSR_rounded = round(TSR, 6)

        # 创建缓存键 (确保所有部分都可哈希)
        cache_key = (L_rounded, TSR_rounded, model_type, features_tuple_const)

        # 检查缓存
        if cache_key in prediction_cache:
            return prediction_cache[cache_key]

        # --- 如果不在缓存中，则计算 ---
        # 注意：这里不再需要传递 features_tuple，因为 build_feature_df 使用原始的 features 列表
        X_pred = build_feature_df(L_rounded, TSR_rounded, features) # 使用原始 features 列表

        # 根据 model_type 选择模型
        current_models = power_models if model_type == 'power' else thrust_models

        if not current_models:
             print(f"警告：在 get_prediction_manual_cache 中找不到或模型为空 '{model_type}'")
             return np.nan # 或者返回一个表示错误的值

        # 执行并行预测
        result = parallel_predict(current_models, X_pred)

        # 存储到缓存
        # 限制缓存大小，防止内存无限增长 (简单的策略：如果超过 N 条，则清空)
        # 你可以实现更复杂的 LRU 逻辑，但这会增加复杂性
        if len(prediction_cache) > 10000: # 设定一个缓存大小上限
             prediction_cache.clear()
             # print("手动预测缓存已清除以限制大小。") # 可选的调试信息
        prediction_cache[cache_key] = result

        return result

    # --- 修改评估函数以使用手动缓存函数 ---

    def evaluate_multi(individual, power_models_dict, thrust_models_dict, features_list):
        """并行化多目标评估函数 (用于 NSGA-II) - 使用手动缓存。"""
        # 注意：power_models_dict, thrust_models_dict, features_list 仍被 DEAP 传递，但我们使用闭包中的模型和手动缓存
        L, TSR = individual[0], individual[1]

        # 调用手动缓存函数
        power = get_prediction_manual_cache(L, TSR, 'power')
        thrust = get_prediction_manual_cache(L, TSR, 'thrust')

        # 处理 NaN
        if np.isnan(power) or np.isnan(thrust):
            return (-float('inf'), float('inf'))

        return (power, thrust)


    def evaluate_single(individual, power_models_dict, thrust_models_dict, features_list, tsr_range):
        """单目标评估函数 (用于区间优化) - 使用手动缓存。"""
        L = individual[0]
        tsr = random.uniform(tsr_range[0], tsr_range[1])

        # 调用手动缓存函数
        power = get_prediction_manual_cache(L, tsr, 'power')
        thrust = get_prediction_manual_cache(L, tsr, 'thrust')

        # 处理 NaN 和除零
        if np.isnan(power) or np.isnan(thrust) or thrust <= 1e-9:
             return (-float('inf'),)

        ratio = power / thrust
        return (ratio,)

    # --- [4/5] 开始优化过程 ---
    print("\n[4/5] 开始优化过程...")
    results_list = []
    all_predictions_list = []

    # --- 4a. 区间优化 (单目标: Max Power/Thrust Ratio) ---
    print("\n--- 4a. 区间优化 (最大化 功率/推力比) ---")
    tsr_ranges = [(3.0, 6.0), (6.0, 9.0), (9.0, 11.0)]

    for tsr_range in tsr_ranges:
        print(f"\n优化 TSR 区间: {tsr_range[0]:.1f} ≤ TSR < {tsr_range[1]:.1f}")
        toolbox_single = setup_deap_single_objective(tsr_range)

        # 注册使用手动缓存的评估函数
        # 仍然需要传递参数给 register，即使 evaluate_single 内部不直接使用所有这些参数
        toolbox_single.register("evaluate", evaluate_single,
                                power_models_dict=power_models,
                                thrust_models_dict=thrust_models,
                                features_list=features, # 传递原始列表
                                tsr_range=tsr_range)

        hof_single = tools.HallOfFame(1)
        stats_single = tools.Statistics(lambda ind: ind.fitness.values)
        stats_single.register("avg", np.mean)
        stats_single.register("max", np.max)

        try:
             # 清空缓存可能有助于隔离不同区间优化的影响（可选）
             # prediction_cache.clear()

             pop_single, logbook_single = algorithms.eaSimple(
                 toolbox_single.population(n=GA_POP_SIZE_SINGLE),
                 toolbox_single,
                 cxpb=GA_CXPB_SINGLE,
                 mutpb=GA_MUTPB_SINGLE,
                 ngen=GA_NGEN_SINGLE,
                 stats=stats_single,
                 halloffame=hof_single,
                 verbose=False
             )

             if hof_single:
                 best_L = hof_single[0][0]
                 representative_tsr = (tsr_range[0] + tsr_range[1]) / 2

                 # 使用手动缓存函数获取最终预测值
                 power_pred = get_prediction_manual_cache(best_L, representative_tsr, 'power')
                 thrust_pred = get_prediction_manual_cache(best_L, representative_tsr, 'thrust')
                 power_thrust_ratio = power_pred / (thrust_pred + 1e-9) if not np.isnan(power_pred) and not np.isnan(thrust_pred) and thrust_pred > 1e-9 else 0

                 print(f"  区间优化结果: L = {best_L:.4f}, 代表性 TSR = {representative_tsr:.2f}")
                 print(f"  预测值: Power = {power_pred:.2f}, Thrust = {thrust_pred:.2f}, Ratio = {power_thrust_ratio:.2f}")

                 result_data = {
                     '优化类型': f'区间优化_TSR_{tsr_range[0]:.1f}-{tsr_range[1]:.1f}',
                     '最优间距比': best_L,
                     '最优TSR': representative_tsr,
                     '预测功率': power_pred,
                     '预测推力': thrust_pred,
                     '功率/推力比': power_thrust_ratio,
                     '预测数据': build_feature_df(best_L, representative_tsr, features).to_dict('records')[0]
                 }
                 results_list.append(result_data)
                 all_predictions_list.append(result_data)
             else:
                 print("  警告：区间优化未能找到有效解。")

        except Exception as e:
            import traceback
            print(f"  错误：在区间 {tsr_range} 进行单目标优化时发生错误:")
            traceback.print_exc() # 打印完整 traceback


    # --- 4b. NSGA-II 多目标优化 ---
    print("\n--- 4b. NSGA-II 多目标优化 (最大化功率, 最小化推力) ---")
    toolbox_multi = setup_deap_multi_objective()

    # 注册使用手动缓存的评估函数
    toolbox_multi.register("evaluate", evaluate_multi,
                           power_models_dict=power_models,
                           thrust_models_dict=thrust_models,
                           features_list=features) # 传递原始列表

    pareto_front = tools.ParetoFront()
    stats_multi = tools.Statistics(lambda ind: ind.fitness.values)
    stats_multi.register("avg", np.mean, axis=0)

    try:
        # 清空缓存可能有助于 NSGA-II 从头开始（可选）
        # prediction_cache.clear()
        # print("  (NSGA-II 前手动缓存已清除)")

        pop_multi, logbook_multi = algorithms.eaMuPlusLambda(
            toolbox_multi.population(n=GA_POP_SIZE_MULTI),
            toolbox_multi,
            mu=GA_MU_MULTI,
            lambda_=GA_LAMBDA_MULTI,
            cxpb=GA_CXPB_MULTI,
            mutpb=GA_MUTPB_MULTI,
            ngen=GA_NGEN_MULTI,
            stats=stats_multi,
            halloffame=pareto_front,
            verbose=True
        )

        print(f"\nNSGA-II 优化完成。找到 {len(pareto_front)} 个 Pareto 最优解。")

        # 处理 Pareto 前沿结果 (使用手动缓存函数获取最终值，虽然理论上它们应该已经被缓存了)
        pareto_results_list = []
        for idx, ind in enumerate(pareto_front):
            L, TSR = ind[0], ind[1]
            # 直接从个体获取 L, TSR，然后用手动缓存函数获取适应度值
            # 这确保我们使用的是一致的预测逻辑
            power_val = get_prediction_manual_cache(L, TSR, 'power')
            thrust_val = get_prediction_manual_cache(L, TSR, 'thrust')

            # 检查 NaN
            if np.isnan(power_val) or np.isnan(thrust_val):
                 print(f"警告：Pareto 解 {idx} (L={L:.4f}, TSR={TSR:.2f}) 产生 NaN 预测，跳过。")
                 continue # 跳过这个无效解

            power_thrust_ratio = power_val / (thrust_val + 1e-9) if thrust_val > 1e-9 else 0

            pareto_sol = {
                '优化类型': 'Pareto前沿',
                '解编号': idx,
                '最优间距比': L,
                '最优TSR': TSR,
                '预测功率': power_val,
                '预测推力': thrust_val,
                '功率/推力比': power_thrust_ratio,
                '预测数据': build_feature_df(L, TSR, features).to_dict('records')[0]
            }
            pareto_results_list.append(pareto_sol)
            all_predictions_list.append(pareto_sol)

        # 查找平衡解
        if pareto_results_list:
             balanced_solution_ind = max(pareto_results_list, key=lambda res: res['功率/推力比'])
             print(f"\n选择的平衡解 (来自 Pareto 前沿，最大功率/推力比):")
             print(f"  L = {balanced_solution_ind['最优间距比']:.4f}, TSR = {balanced_solution_ind['最优TSR']:.2f}")
             print(f"  Power = {balanced_solution_ind['预测功率']:.2f}, Thrust = {balanced_solution_ind['预测推力']:.2f}, Ratio = {balanced_solution_ind['功率/推力比']:.2f}")

             balanced_result = balanced_solution_ind.copy()
             balanced_result['优化类型'] = 'NSGA-II平衡解'
             results_list.append(balanced_result)
        else:
             print("警告：NSGA-II 未能找到有效的 Pareto 最优解 (可能所有解都产生了 NaN)。")


    except Exception as e:
         import traceback
         print(f"错误：在 NSGA-II 多目标优化过程中发生错误:")
         traceback.print_exc()


    # 5. 保存结果与可视化
    print("\n[5/5] 保存结果与可视化...")

    if not results_list:
        print("警告：没有优化结果可供保存。")
        return

    # Combine all results into DataFrames
    # Main results (single objectives + balanced multi-objective)
    results_df = pd.DataFrame(results_list)
    # All predictions (includes all pareto points)
    all_predictions_df = pd.DataFrame(all_predictions_list)

    # Round numeric columns for display/saving
    numeric_cols = ['最优间距比', '最优TSR', '预测功率', '预测推力', '功率/推力比']
    for df in [results_df, all_predictions_df]:
        for col in numeric_cols:
            if col in df.columns:
                # Handle potential non-numeric types if necessary before rounding
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # Choose appropriate rounding precision
                if col == '最优间距比':
                    df[col] = df[col].round(4)
                else:
                    df[col] = df[col].round(2)

    # Save results
    results_cache_file = RESULTS_CACHE_DIR / "optimization_results.csv"
    all_predictions_file = PREDICTIONS_DIR / "all_predictions_details.csv" # More descriptive name

    try:
        save_cache(results_df, "results") # Use the cache function for consistency
        print(f"- 主要优化结果已保存至: {results_cache_file}")

        # Save detailed predictions (including Pareto points and input features)
        # Extract '预测数据' dict into separate columns for easier analysis in CSV
        pred_data_expanded = pd.json_normalize(all_predictions_df['预测数据'])
        all_predictions_df_expanded = pd.concat(
            [all_predictions_df.drop('预测数据', axis=1), pred_data_expanded],
            axis=1
        )
        all_predictions_df_expanded.to_csv(all_predictions_file, index=False)
        print(f"- 所有预测详情已保存至: {all_predictions_file}")

    except Exception as e:
        print(f"错误：保存结果文件时出错: {e}")


    # Visualize Pareto Front (if NSGA-II ran successfully and found solutions)
    pareto_df = all_predictions_df[all_predictions_df['优化类型'] == 'Pareto前沿']
    if not pareto_df.empty:
        plt.figure(figsize=(10, 6))
        plt.scatter(pareto_df['预测推力'], pareto_df['预测功率'],
                    c='red', label='Pareto 前沿解', alpha=0.7)

        # Highlight the balanced solution if found
        balanced_sol_df = results_df[results_df['优化类型'] == 'NSGA-II平衡解']
        if not balanced_sol_df.empty:
            plt.scatter(balanced_sol_df['预测推力'], balanced_sol_df['预测功率'],
                        c='blue', s=100, label='平衡解 (最大功率/推力比)', edgecolors='black')

        plt.xlabel("预测推力 (N)")
        plt.ylabel("预测功率 (W)")
        plt.title("功率-推力 Pareto 前沿 (NSGA-II)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout() # Adjust layout
        pareto_plot_file = PREDICTIONS_DIR / "pareto_front.png"
        try:
            plt.savefig(pareto_plot_file)
            print(f"- Pareto 前沿图已保存至: {pareto_plot_file}")
        except Exception as e:
            print(f"错误：保存 Pareto 图时出错: {e}")
        # plt.show() # Optionally display the plot directly
        plt.close() # Close the plot figure
    else:
        print("未找到 Pareto 前沿数据进行绘图。")

    # --- Final Summary ---
    print("\n--- 优化完成 ---")
    print("\n关键结果摘要：")
    # Print only the main results (single objective + balanced)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    overall_start_time = time.time()
    main()
    overall_end_time = time.time()
    total_duration = overall_end_time - overall_start_time
    print(f"\n总执行时间: {time.strftime('%H:%M:%S', time.gmtime(total_duration))}")