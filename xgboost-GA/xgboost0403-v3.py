import pandas as pd
import numpy as np
import re
import os
from tqdm import tqdm
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms
import random

# ------------------------- 基础功能函数 -------------------------
def parse_filename(filename):
    """解析文件名，保留原始数值精度"""
    pattern = r'.*L([0-9.]+)TSR([0-9.]+)\.T([12])'
    match = re.match(pattern, filename)
    if match:
        return {
            'spacing_ratio': float(match.group(1)),
            'tsr': float(match.group(2)),
            'turbine_no': int(match.group(3))
        }
    return None

def load_dataset(base_dir, target='Power'):
    """加载并结构化数据集"""
    dataset = pd.DataFrame()
    
    for filename in tqdm(os.listdir(base_dir), desc=f"加载{target}数据"):
        if not filename.endswith('.csv'):
            continue
            
        file_info = parse_filename(filename)
        if not file_info:
            continue
            
        try:
            file_path = os.path.join(base_dir, filename)
            df = pd.read_csv(file_path)
            
            # 处理数据异常
            target_data = df[target].replace([np.inf, -np.inf], np.nan).ffill().values
            if len(target_data) != 4236:
                continue
                
            # 构建时间序列特征
            time_features = {f"t_{i}": val for i, val in enumerate(target_data)}
            
            record = {
                '间距比': file_info['spacing_ratio'],
                '叶速比': file_info['tsr'],
                '叶轮编号': file_info['turbine_no'],
                **time_features
            }
            dataset = pd.concat([dataset, pd.DataFrame([record])], ignore_index=True)
            
        except Exception as e:
            print(f"文件处理错误 {filename}: {str(e)}")
            
    return dataset

# ------------------------- 模型训练函数 -------------------------
def train_prediction_models(df):
    """训练时间序列预测模型"""
    # 特征工程
    df_eng = df.copy()
    df_eng['L_x_TSR'] = df_eng['间距比'] * df_eng['叶速比']
    df_eng['TSR_sq'] = df_eng['叶速比'] ** 2
    feature_cols = ['间距比', '叶速比', '叶轮编号', 'L_x_TSR', 'TSR_sq']
    
    # 筛选有效时间点
    target_cols = [col for col in df.columns if col.startswith('t_')]
    valid_targets = [col for col in target_cols if df_eng[col].notnull().all()]
    
    # 超参数优化
    xgb = XGBRegressor(objective='reg:squarederror', n_jobs=-1)
    param_dist = {
        'n_estimators': randint(100, 1000),
        'learning_rate': uniform(0.01, 0.3),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'gamma': uniform(0, 0.5),
        'reg_alpha': uniform(0, 1),
        'reg_lambda': uniform(0, 1)
    }
    
    search = RandomizedSearchCV(
        xgb, param_dist, n_iter=50, cv=5, 
        scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    
    # 训练所有时间点模型
    models = {}
    X = df_eng[feature_cols]
    for target in tqdm(valid_targets, desc="训练模型"):
        y = df_eng[target]
        search.fit(X, y)
        best_model = XGBRegressor(**search.best_params_)
        best_model.fit(X, y)
        models[target] = best_model
        
    return models, valid_targets, feature_cols

# ------------------------- DEAP优化框架配置 -------------------------
def setup_deap(opt_type, fixed_val=None):
    """配置DEAP工具箱"""
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    
    if opt_type == "L":
        creator.create("Individual", list, fitness=creator.FitnessMax)
        toolbox = base.Toolbox()
        toolbox.register("attr_float", random.uniform, 0.01, 0.20)
        toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
    elif opt_type == "TSR":
        creator.create("Individual", list, fitness=creator.FitnessMax)
        toolbox = base.Toolbox()
        toolbox.register("attr_float", random.uniform, 4.0, 11.0)
        toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
    else:
        creator.create("Individual", list, fitness=creator.FitnessMax)
        toolbox = base.Toolbox()
        toolbox.register("attr_L", random.uniform, 0.01, 0.20)
        toolbox.register("attr_TSR", random.uniform, 4.0, 11.0)
        toolbox.register("individual", tools.initCycle, creator.Individual,
                        (toolbox.attr_L, toolbox.attr_TSR), n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
    return toolbox

def evaluate_fitness(individual, opt_type, fixed_val, power_models, thrust_models, features):
    """适应度评估函数"""
    try:
        # 解析参数
        if opt_type == "L":
            L, TSR = individual[0], fixed_val
        elif opt_type == "TSR":
            L, TSR = fixed_val, individual[0]
        else:
            L, TSR = individual
            
        # 构建特征向量
        X_pred = pd.DataFrame([{
            '间距比': L,
            '叶速比': TSR,
            '叶轮编号': 1,
            'L_x_TSR': L * TSR,
            'TSR_sq': TSR ** 2
        }], columns=features)
        
        # 预测功率和推力
        power = np.mean([model.predict(X_pred)[0] for model in power_models.values()])
        thrust = np.mean([model.predict(X_pred)[0] for model in thrust_models.values()])
        
        return (power - 0.1 * thrust,)  # 加权适应度
        
    except:
        return (-np.inf,)

# ------------------------- 优化执行函数 -------------------------
def run_optimization(opt_type, fixed_val, power_models, thrust_models, features):
    """执行优化流程"""
    toolbox = setup_deap(opt_type, fixed_val)
    
    # 注册遗传算子
    toolbox.register("evaluate", evaluate_fitness, 
                    opt_type=opt_type, 
                    fixed_val=fixed_val,
                    power_models=power_models,
                    thrust_models=thrust_models,
                    features=features)
    
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # 约束处理
    def check_bounds(individual):
        if opt_type == "L":
            individual[0] = np.clip(individual[0], 0.01, 0.20)
        elif opt_type == "TSR":
            individual[0] = np.clip(individual[0], 4.0, 11.0)
        else:
            individual[0] = np.clip(individual[0], 0.01, 0.20)
            individual[1] = np.clip(individual[1], 4.0, 11.0)
        return individual,
    
    toolbox.decorate("mate", check_bounds)
    toolbox.decorate("mutate", check_bounds)
    
    # 运行算法
    pop = toolbox.population(n=100)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.3,
                                   ngen=100, stats=stats, halloffame=hof,
                                   verbose=False)
    
    return hof[0]

# ------------------------- 主程序 -------------------------
def main():
    # 初始化配置
    data_dir = r"C:\Users\admin\Desktop\串列优化\xgboost-GA"
    output_dir = os.path.join(data_dir, "优化结果")
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据并训练模型
    print("正在加载数据...")
    power_df = load_dataset(data_dir, 'Power')
    thrust_df = load_dataset(data_dir, 'Thrust')
    
    print("\n训练功率预测模型...")
    power_models, power_targets, features = train_prediction_models(power_df)
    print("\n训练推力预测模型...")
    thrust_models, thrust_targets, _ = train_prediction_models(thrust_df)
    
    # 优化结果存储
    results = []
    
    # 类型1: 固定TSR优化L
    print("\n优化类型1: 固定TSR优化间距比")
    tsr_values = np.unique(power_df['叶速比'])
    for tsr in tqdm(tsr_values, desc="TSR进度"):
        best_L = run_optimization("L", tsr, power_models, thrust_models, features)
        results.append({
            '类型': '固定TSR',
            'TSR': tsr,
            '最优间距比': best_L[0],
            '数据集中存在': '是' if tsr in tsr_values else '否'
        })
    
    # 类型2: 固定L优化TSR
    print("\n优化类型2: 固定间距比优化TSR")
    L_values = np.unique(power_df['间距比'])
    for L in tqdm(L_values, desc="间距比进度"):
        best_TSR = run_optimization("TSR", L, power_models, thrust_models, features)
        results.append({
            '类型': '固定间距比',
            '间距比': L,
            '最优TSR': best_TSR[0],
            '数据集中存在': '是' if L in L_values else '否'
        })
    
    # 类型3: 联合优化
    print("\n优化类型3: 联合优化")
    best_combo = run_optimization("both", None, power_models, thrust_models, features)
    results.append({
        '类型': '联合优化',
        '最优间距比': best_combo[0],
        '最优TSR': best_combo[1],
        '数据集中存在': '否'  # 联合优化结果通常不在原始数据集中
    })
    
    # 保存结果
    results_df = pd.DataFrame(results)
    results_path = os.path.join(output_dir, "优化结果汇总.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\n优化结果已保存至: {results_path}")
    
    # 可视化结果
    plt.figure(figsize=(12, 6))
    
    # 固定TSR结果
    plt.subplot(121)
    fixed_tsr = results_df[results_df['类型'] == '固定TSR']
    plt.plot(fixed_tsr['TSR'], fixed_tsr['最优间距比'], 'bo-')
    plt.xlabel('TSR')
    plt.ylabel('最优间距比')
    plt.title('固定TSR优化结果')
    
    # 固定L结果
    plt.subplot(122)
    fixed_L = results_df[results_df['类型'] == '固定间距比']
    plt.plot(fixed_L['间距比'], fixed_L['最优TSR'], 'rs-')
    plt.xlabel('间距比')
    plt.ylabel('最优TSR')
    plt.title('固定间距比优化结果')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "优化结果可视化.png"))
    print("可视化结果已生成")

if __name__ == "__main__":
    main()