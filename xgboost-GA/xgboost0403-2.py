import pandas as pd
import numpy as np
import re
import os
from tqdm import tqdm
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# Added imports for optimization
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from scipy.stats import uniform, randint
import matplotlib.pyplot as plt

# --- Keep parse_filename, load_dataset, calculate_metrics, save_metrics, main as they were ---

def parse_filename(filename):
    """解析文件名，完全保留原始数值精度"""
    pattern = r'.*L([0-9.]+)TSR([0-9.]+)\.T([12])'
    match = re.match(pattern, filename)
    if match:
        return {
            'spacing_ratio': float(match.group(1)),  # 直接转为float，不round
            'tsr': float(match.group(2)),          # 直接转为float，不round
            'turbine_no': int(match.group(3))
        }
    return None

def load_dataset(base_dir, target='Power'):
    """加载并结构化数据集，支持不同目标列（如Power或Thrust）"""
    dataset = pd.DataFrame()

    for filename in tqdm(os.listdir(base_dir), desc=f"加载{target}数据文件"):
        if not filename.endswith('.csv'):
            continue

        file_info = parse_filename(filename)
        if not file_info:
            continue

        try:
            file_path = os.path.join(base_dir, filename)
            # 读取目标列数据
            target_data = pd.read_csv(file_path, header=0)[target].values.astype(float)
            
            # 检查数据长度是否为4236
            if len(target_data) != 4236:
                print(f"文件 {filename} 数据长度异常: {len(target_data)} != 4236")
                continue

            # 处理无效值
            if np.any(~np.isfinite(target_data)):
                invalid_indices = np.where(~np.isfinite(target_data))[0]
                print(f"文件 {filename} 在以下位置有无效值: {invalid_indices}")
                target_data[~np.isfinite(target_data)] = np.nanmedian(target_data)

            # 创建时间序列列
            time_columns = {f"t_{i}": val for i, val in enumerate(target_data)}

            # 合并特征数据
            record = {
                '间距比': file_info['spacing_ratio'],
                '叶速比': file_info['tsr'],
                '叶轮编号': file_info['turbine_no'],
                **time_columns
            }
            dataset = pd.concat([dataset, pd.DataFrame([record])], ignore_index=True)

        except Exception as e:
            print(f"文件处理错误 {filename}: {str(e)}")
            continue

    return dataset

# --- MODIFIED FUNCTION ---
def train_prediction_models(df):
    """
    训练模型，引入特征工程和超参数优化，跳过无效时间点。
    超参数优化基于代表性时间点进行，然后应用于所有时间点模型。
    """
    models = {}
    base_feature_cols = ['间距比', '叶速比', '叶轮编号']
    target_cols = [col for col in df.columns if col.startswith('t_')]

    # --- 1. Feature Engineering ---
    print("进行特征工程...")
    df_eng = df.copy()
    # Interaction Feature
    df_eng['L_x_TSR'] = df_eng['间距比'] * df_eng['叶速比']
    # Polynomial Feature (Example: TSR squared)
    df_eng['TSR_sq'] = df_eng['叶速比'] ** 2
    # Consider turbine-specific features if needed, e.g.:
    # df_eng['TSR_T1'] = df_eng['叶速比'] * (df_eng['叶轮编号'] == 1)
    # df_eng['TSR_T2'] = df_eng['叶速比'] * (df_eng['叶轮编号'] == 2)

    # Update feature columns list
    engineered_feature_cols = base_feature_cols + ['L_x_TSR', 'TSR_sq'] # Add engineered feature names here
    print(f"使用的特征: {engineered_feature_cols}")

    # Check which time points have valid data across all samples
    valid_targets = [col for col in target_cols if df_eng[col].notnull().all()]
    print(f"有效时间点数量: {len(valid_targets)}/{len(target_cols)}")
    if not valid_targets:
        print("没有有效的时间点可供训练。")
        return {}, []

    # --- 2. Hyperparameter Tuning (using RandomizedSearchCV on a representative target) ---
    print("开始超参数优化...")
    # Select a representative target for tuning (e.g., middle one or one with high variance)
    representative_target = valid_targets[len(valid_targets) // 2]
    print(f"使用时间点 '{representative_target}' 进行超参数优化...")

    X_tune = df_eng[engineered_feature_cols]
    y_tune = df_eng[representative_target]

    # Define the parameter distribution for RandomizedSearchCV
    # Adjust ranges based on typical XGBoost values and computational budget
    param_dist = {
        'n_estimators': randint(100, 1000),
        'learning_rate': uniform(0.01, 0.3), # Often lower is better with more estimators
        'max_depth': randint(3, 10),         # Deeper trees capture more interactions
        'subsample': uniform(0.6, 0.4),      # Fraction of samples used per tree (0.6 to 1.0)
        'colsample_bytree': uniform(0.6, 0.4), # Fraction of features used per tree
        'gamma': uniform(0, 0.5),            # Minimum loss reduction required for split
        'reg_alpha': uniform(0, 1),          # L1 regularization
        'reg_lambda': uniform(0, 1),         # L2 regularization
    }

    # Setup RandomizedSearchCV
    xgb_reg = XGBRegressor(objective='reg:squarederror', n_jobs=1, random_state=42) # n_jobs=1 for search to avoid oversubscribing cores with CV

    # n_iter: number of parameter settings sampled. Increase for better search, decrease for speed.
    # cv: number of cross-validation folds.
    random_search = RandomizedSearchCV(
        estimator=xgb_reg,
        param_distributions=param_dist,
        n_iter=50,  # Adjust based on time/resources (e.g., 20-100)
        cv=5,       # 5-fold cross-validation
        scoring='neg_root_mean_squared_error', # Optimize for lower RMSE
        n_jobs=-1,  # Use all available cores for the cross-validation fits
        random_state=42, # For reproducibility
        verbose=1    # Show progress
    )

    # Fit RandomizedSearchCV on the data for the representative target
    random_search.fit(X_tune, y_tune)

    best_params = random_search.best_params_
    print(f"\n优化找到的最佳参数: {best_params}")
    print(f"最佳RMSE (负值): {random_search.best_score_}")

    # --- 3. Train Final Models using Best Parameters ---
    print("\n使用优化后的参数为所有时间点训练最终模型...")
    X_final = df_eng[engineered_feature_cols]

    for target in tqdm(valid_targets, desc="训练时间点模型"):
        y_final = df_eng[target]

        # Instantiate model with best parameters found
        final_model = XGBRegressor(
            objective='reg:squarederror',
            n_jobs=-1, # Use all cores for final training
            random_state=42,
            **best_params # Unpack the best parameters dictionary
        )

        # Train on the entire dataset for this target
        final_model.fit(X_final, y_final)
        models[target] = final_model

    return models, valid_targets, engineered_feature_cols

# --- Need the rest of the functions for the script to run ---

def calculate_metrics(true_values, pred_values):
    """计算评估指标"""
    if true_values is None or len(true_values) == 0 or np.all(np.isnan(true_values)):
         print("警告: 无法计算指标，真实值无效或缺失。")
         return None
    if pred_values is None or len(pred_values) == 0:
        print("警告: 无法计算指标，预测值无效或缺失。")
        return None
    if len(true_values) != len(pred_values):
         print(f"警告: 真实值 ({len(true_values)}) 和预测值 ({len(pred_values)}) 长度不匹配。")
         return None

    # Filter out NaN from true values if they exist (shouldn't happen with imputation)
    valid_indices = ~np.isnan(true_values)
    if not np.any(valid_indices):
        print("警告: 真实值中没有有效数据点。")
        return None

    true_values_clean = true_values[valid_indices]
    pred_values_clean = pred_values[valid_indices]

    if len(true_values_clean) < 2:
         print("警告: 清理后有效数据点不足2个，无法计算某些指标。")
         return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}


    # Check for constant values which make normalization and R2 problematic
    min_true, max_true = np.min(true_values_clean), np.max(true_values_clean)
    min_pred, max_pred = np.min(pred_values_clean), np.max(pred_values_clean)

    if max_true - min_true < 1e-9: # Avoid division by zero or near-zero
        print("警告: 真实值几乎恒定，归一化和R2可能无意义。")
        norm_true = np.zeros_like(true_values_clean) # Or handle as appropriate
    else:
        norm_true = (true_values_clean - min_true) / (max_true - min_true)

    if max_pred - min_pred < 1e-9:
        print("警告: 预测值几乎恒定，归一化可能无意义。")
        # Decide how to handle this. Maybe normalize based on true range?
        # Or assign a default value. For now, let's normalize to 0.
        norm_pred = np.zeros_like(pred_values_clean)
        # Alternatively, if true range is valid:
        # if max_true - min_true >= 1e-9:
        #     norm_pred = (pred_values_clean - min_true) / (max_true - min_true)
        # else: # Both constant, treat as perfect match in normalized space?
        #     norm_pred = np.zeros_like(pred_values_clean)

    else:
        # Normalize predictions using the *true value* range for better comparison
        if max_true - min_true >= 1e-9:
             norm_pred = (pred_values_clean - min_true) / (max_true - min_true)
        else: # True is constant, can't normalize pred relative to it meaningfully
             norm_pred = (pred_values_clean - np.min(pred_values_clean)) / (np.max(pred_values_clean) - np.min(pred_values_clean))


    # Ensure lengths still match after potential filtering/handling
    if len(norm_true) != len(norm_pred):
         print("警告: 归一化后长度不匹配，跳过指标计算。")
         return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}
    if len(norm_true) == 0:
         print("警告: 归一化后无有效数据，跳过指标计算。")
         return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}


    try:
        mse = mean_squared_error(norm_true, norm_pred)
        mae = mean_absolute_error(norm_true, norm_pred)
        # R2 can be tricky with normalization or constant data
        # Use sklearn's calculation which handles some edge cases
        r2 = r2_score(norm_true, norm_pred)

        return {
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAE': mae,
            'R2': r2
        }
    except ValueError as e:
        print(f"计算指标时出错: {e}")
        return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}


def save_metrics(metrics_records, output_dir):
    """保存评估指标，按T1、T2排序"""
    if not metrics_records:
        print("没有评估指标可保存。")
        return

    # 将指标记录转换为DataFrame并排序
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df = metrics_df.sort_values(['间距比', '叶速比', '叶轮编号'])  # 先按参数排序

    # 保存完整指标
    metrics_file = os.path.join(output_dir, '评估指标汇总_优化后.csv') # Changed filename
    metrics_df.to_csv(metrics_file, index=False, float_format='%.6f') # Format float precision
    print(f"优化后的评估指标已保存到: {metrics_file}")

    # 按T1/T2分组保存（可选）
    for turbine_no in [1, 2]:
        subset = metrics_df[metrics_df['叶轮编号'] == turbine_no]
        if not subset.empty:
            subset_file = os.path.join(output_dir, f'评估指标_T{turbine_no}_优化后.csv') # Changed filename
            subset.to_csv(subset_file, index=False, float_format='%.6f')
            print(f"优化后的 T{turbine_no} 指标已保存到: {subset_file}")

def predict_average(models, L, tsr, turbine_no, feature_cols, valid_targets):
    """预测指定参数下某涡轮的平均值"""
    features = {
        '间距比': L,
        '叶速比': tsr,
        '叶轮编号': turbine_no,
        'L_x_TSR': L * tsr,
        'TSR_sq': tsr ** 2
    }
    input_df = pd.DataFrame([features], columns=feature_cols)
    predictions = []
    for time_col in valid_targets:
        model = models[time_col]
        pred = model.predict(input_df)[0]
        predictions.append(pred)
    return np.mean(predictions) if predictions else 0

def tournament_selection(fitness, pop_size, tournament_size=3):
    """锦标赛选择"""
    selected_indices = []
    for _ in range(pop_size):
        candidates = np.random.choice(len(fitness), tournament_size, replace=False)
        winner = candidates[np.argmax([fitness[i] for i in candidates])]
        selected_indices.append(winner)
    return selected_indices

def genetic_algorithm(optimization_type, fixed_value, power_models, thrust_models, feature_cols, 
                      common_targets, lambda_weight=0.1, pop_size=30, generations=50):
    """通用遗传算法框架"""
    # 参数范围设置
    L_bounds = (0.01, 0.20)
    TSR_bounds = (4.0, 11.0)
    
    # 初始化种群
    if optimization_type == 'L':
        population = np.random.uniform(L_bounds[0], L_bounds[1], pop_size)
    elif optimization_type == 'TSR':
        population = np.random.uniform(TSR_bounds[0], TSR_bounds[1], pop_size)
    else:
        population = np.column_stack((
            np.random.uniform(L_bounds[0], L_bounds[1], pop_size),
            np.random.uniform(TSR_bounds[0], TSR_bounds[1], pop_size)
        ))

    for gen in tqdm(range(generations), desc="进化进度"):
        fitness = []
        for individual in population:
            if optimization_type == 'L':
                L, TSR = individual, fixed_value
            elif optimization_type == 'TSR':
                L, TSR = fixed_value, individual
            else:
                L, TSR = individual

            # 预测T1和T2的值
            try:
                power_t1 = predict_average(power_models, L, TSR, 1, feature_cols, common_targets)
                thrust_t1 = predict_average(thrust_models, L, TSR, 1, feature_cols, common_targets)
                power_t2 = predict_average(power_models, L, TSR, 2, feature_cols, common_targets)
                thrust_t2 = predict_average(thrust_models, L, TSR, 2, feature_cols, common_targets)
                
                total_power = power_t1 + power_t2
                total_thrust = thrust_t1 + thrust_t2
                fitness_value = total_power - lambda_weight * total_thrust
            except:
                fitness_value = -np.inf
            fitness.append(fitness_value)

        # 选择
        selected_idx = tournament_selection(fitness, pop_size)
        selected = population[selected_idx]

        # 交叉和变异
        new_population = []
        for i in range(0, pop_size, 2):
            p1, p2 = selected[i], selected[i+1]

            # 算术交叉
            if np.random.rand() < 0.8:
                alpha = np.random.rand()
                if optimization_type == 'both':
                    c1 = alpha * p1 + (1-alpha) * p2
                    c2 = alpha * p2 + (1-alpha) * p1
                else:
                    c1 = alpha * p1 + (1-alpha) * p2
                    c2 = alpha * p2 + (1-alpha) * p1
            else:
                c1, c2 = p1, p2

            # 高斯变异
            for child in [c1, c2]:
                if np.random.rand() < 0.1:
                    if optimization_type == 'both':
                        child += np.random.normal(0, 0.1, 2)
                        child[0] = np.clip(child[0], *L_bounds)
                        child[1] = np.clip(child[1], *TSR_bounds)
                    else:
                        mutation = np.random.normal(0, 0.1)
                        if optimization_type == 'L':
                            child = np.clip(child + mutation, *L_bounds)
                        else:
                            child = np.clip(child + mutation, *TSR_bounds)
                new_population.append(child)

        population = np.array(new_population[:pop_size])

    # 找到最优解
    best_idx = np.argmax(fitness)
    return population[best_idx]


def main():
    # 配置路径
    data_dir = r'C:\Users\admin\Desktop\串列优化\xgboost-GA'
    output_dir = r'C:\Users\admin\Desktop\串列优化\xgboost-GA\optimization_results'
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据集
    print("正在加载功率数据集...")
    power_df = load_dataset(data_dir, target='Power')
    print("\n正在加载推力数据集...")
    thrust_df = load_dataset(data_dir, target='Thrust')

    # 检查数据有效性
    if power_df.empty or thrust_df.empty:
        raise ValueError("数据集加载失败，请检查数据文件")

    # 训练预测模型
    print("\n训练功率预测模型...")
    power_models, power_targets, feature_cols = train_prediction_models(power_df)
    print("\n训练推力预测模型...")
    thrust_models, thrust_targets, _ = train_prediction_models(thrust_df)

    # 获取共同有效时间点
    common_targets = list(set(power_targets) & set(thrust_targets))
    if not common_targets:
        raise ValueError("功率和推力模型的有效时间点不匹配")

    # 遗传算法参数配置
    OPTIM_CONFIG = {
        'lambda_weight': 0.15,  # 功率与推力的权衡系数
        'pop_size': 50,
        'generations': 100,
        'mutation_rate': 0.2,
        'bounds': {
            'L': (0.01, 0.20),
            'TSR': (4.0, 11.0)
        }
    }

    # 结果存储
    optimization_results = []

    # ------------------------- 优化类型1：固定TSR优化L -------------------------
    print("\n正在进行固定TSR优化间距比...")
    # 获取数据集中所有唯一TSR值（保持原始精度）
    existing_TSRs = np.unique(thrust_df['叶速比'].values)
    
    for tsr in tqdm(existing_TSRs, desc="TSR优化进度"):
        best_L = genetic_algorithm(
            optimization_type='L',
            fixed_value=tsr,
            power_models=power_models,
            thrust_models=thrust_models,
            feature_cols=feature_cols,
            valid_targets=common_targets,
            **OPTIM_CONFIG
        )
        
        # 记录结果
        optimization_results.append({
            '优化类型': '固定TSR',
            '固定TSR': f"{tsr:.4f}",
            '最优间距比': f"{best_L:.4f}",
            '是否在数据集中': '是' if tsr in existing_TSRs else '否'
        })

    # ------------------------- 优化类型2：固定L优化TSR -------------------------
    print("\n正在进行固定间距比优化TSR...")
    # 获取数据集中所有唯一间距比值（保持原始精度）
    existing_Ls = np.unique(power_df['间距比'].values)
    
    for L in tqdm(existing_Ls, desc="间距比优化进度"):
        best_TSR = genetic_algorithm(
            optimization_type='TSR',
            fixed_value=L,
            power_models=power_models,
            thrust_models=thrust_models,
            feature_cols=feature_cols,
            valid_targets=common_targets,
            **OPTIM_CONFIG
        )
        
        # 记录结果
        optimization_results.append({
            '优化类型': '固定间距比',
            '固定间距比': f"{L:.4f}",
            '最优TSR': f"{best_TSR:.4f}",
            '是否在数据集中': '是' if L in existing_Ls else '否'
        })

    # ------------------------- 优化类型3：联合优化 -------------------------
    print("\n正在进行联合优化间距比和TSR...")
    best_combination = genetic_algorithm(
        optimization_type='both',
        fixed_value=None,
        power_models=power_models,
        thrust_models=thrust_models,
        feature_cols=feature_cols,
        valid_targets=common_targets,
        **OPTIM_CONFIG
    )
    
    # 验证最优解是否在数据集中
    in_dataset = any(
        np.isclose(power_df['间距比'], best_combination[0]) & 
        np.isclose(power_df['叶速比'], best_combination[1])
    )
    
    optimization_results.append({
        '优化类型': '联合优化',
        '最优间距比': f"{best_combination[0]:.4f}",
        '最优TSR': f"{best_combination[1]:.4f}",
        '是否在数据集中': '是' if in_dataset else '否'
    })

    # ------------------------- 保存优化结果 -------------------------
    results_df = pd.DataFrame(optimization_results)
    results_file = os.path.join(output_dir, '全局优化结果.csv')
    results_df.to_csv(results_file, index=False, float_format='%.4f')
    print(f"\n优化结果已保存至: {results_file}")

    # ------------------------- 结果可视化 -------------------------
    plt.figure(figsize=(15, 6))
    
    # 绘制固定TSR优化结果
    plt.subplot(1, 2, 1)
    fixed_tsr_df = results_df[results_df['优化类型'] == '固定TSR']
    plt.plot(pd.to_numeric(fixed_tsr_df['固定TSR']), 
             pd.to_numeric(fixed_tsr_df['最优间距比']), 
             'bo-', label='最优L')
    plt.xlabel('TSR')
    plt.ylabel('最优间距比')
    plt.title('固定TSR优化结果')
    plt.grid(True)

    # 绘制固定L优化结果
    plt.subplot(1, 2, 2)
    fixed_L_df = results_df[results_df['优化类型'] == '固定间距比']
    plt.plot(pd.to_numeric(fixed_L_df['固定间距比']), 
             pd.to_numeric(fixed_L_df['最优TSR']), 
             'ro-', label='最优TSR')
    plt.xlabel('间距比')
    plt.ylabel('最优TSR')
    plt.title('固定间距比优化结果')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '优化结果可视化.png'))
    print(f"可视化结果已保存至: {os.path.join(output_dir, '优化结果可视化.png')}")



if __name__ == '__main__':
    main()