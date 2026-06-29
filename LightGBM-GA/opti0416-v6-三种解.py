import pandas as pd
import numpy as np
import re
import os
import random
import joblib
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from tqdm import tqdm
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# 修复DEAP类型冲突问题
if 'FitnessMulti' in creator.__dict__:
    del creator.FitnessMulti
if 'Individual' in creator.__dict__:
    del creator.Individual

creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))
creator.create("Individual", list, fitness=creator.FitnessMulti)

# 中文显示配置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------- 功能函数 -------------------------
def add_time_features(df):
    df['rated_rpm'] = np.where(df['turbine'] == 0, 10.59, 12.1)
    df['rotor_period'] = (2 * np.pi) / (df['tsr'] * df['rated_rpm'])
    df['sin_time'] = np.sin(2 * np.pi * df['Time'] / df['rotor_period'])
    df['cos_time'] = np.cos(2 * np.pi * df['Time'] / df['rotor_period'])
    return df.drop(['rated_rpm', 'rotor_period'], axis=1)

def load_data(folder_path):
    df_list = []
    files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    for file in tqdm(files, desc="加载文件"):
        match = re.match(r".*L([0-9.]+)TSR([0-9.]+)\.(T[12])\.csv", file)
        if match:
            try:
                spacing = float(match.group(1))
                tsr = round(float(match.group(2)), 2)
                turbine = 0 if match.group(3) == 'T1' else 1
                data = pd.read_csv(os.path.join(folder_path, file))
                data = data[(data['Time'] >= 60.0) & (data['Time'] <= 660.0)]
                data['spacing_ratio'] = spacing
                data['tsr'] = tsr
                data['turbine'] = turbine
                data = add_time_features(data)
                df_list.append(data)
            except Exception as e:
                print(f"加载 {file} 失败: {str(e)}")
    return pd.concat(df_list, ignore_index=True) if df_list else None

# ------------------------- 模型训练 -------------------------
def train_model(data, feature_cols, target_col):
    X = data[feature_cols]
    y = data[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    opt = BayesSearchCV(
        lgb.LGBMRegressor(device='gpu', random_state=42),
        {
            'n_estimators': Integer(100, 500),
            'learning_rate': Real(0.01, 0.2, 'log-uniform'),
            'max_depth': Integer(3, 12),
            'num_leaves': Integer(20, 100)
        },
        n_iter=30,
        cv=3,
        n_jobs=-1
    )
    
    opt.fit(X_train, y_train)
    print(f"{target_col}模型R²: {r2_score(y_test, opt.predict(X_test)):.4f}")
    return opt.best_estimator_

# ------------------------- 评估函数 -------------------------
def evaluate(params, models, features):
    tsr, spacing = params
    # 强制参数在有效范围内
    tsr = np.clip(tsr, 4.0, 11.0)
    spacing = np.clip(spacing, 0.01, 0.20)
    
    total_power = []
    total_thrust = []
    for t_id in [0, 1]:
        data = pd.DataFrame({
            'Time': np.arange(60.0566, 660.0, 0.1417),
            'spacing_ratio': spacing,
            'tsr': tsr,
            'turbine': t_id
        })
        data = add_time_features(data)
        power = np.mean(models['Power'].predict(data[features]))
        thrust = np.mean(models['Thrust'].predict(data[features]))
        total_power.append(power)
        total_thrust.append(thrust)
    return (np.mean(total_power), np.mean(total_thrust))

# 在优化函数中增加解选择逻辑
def select_pareto_solutions(pareto_front):
    """从帕累托前沿中选择三种最优解"""
    if len(pareto_front) == 0:
        return []
    
    # 标准化目标值
    powers = np.array([ind.fitness.values[0] for ind in pareto_front])
    thrusts = np.array([-ind.fitness.values[1] for ind in pareto_front])  # 注意权重符号
    
    # 计算标准化得分
    power_norm = (powers - np.min(powers)) / (np.max(powers) - np.min(powers) + 1e-8)
    thrust_norm = (thrusts - np.min(thrusts)) / (np.max(thrusts) - np.min(thrusts) + 1e-8)
    
    # 定义三种选择标准
    solutions = []
    
    # 1. 最大功率解
    max_power_idx = np.argmax(powers)
    solutions.append(('MaxPower', pareto_front[max_power_idx]))
    
    # 2. 最小推力解
    min_thrust_idx = np.argmin(thrusts)
    solutions.append(('MinThrust', pareto_front[min_thrust_idx]))
    
    # 3. 平衡解（功率/推力比最大）
    balance_scores = power_norm / (thrust_norm + 1e-8)
    balance_idx = np.argmax(balance_scores)
    solutions.append(('Balanced', pareto_front[balance_idx]))
    
    return solutions

# ------------------------- 优化算法 -------------------------
def optimize_parameters(models, features, mode, fixed_value=None, 
                       tsr_bounds=(4.0, 11.0), spacing_bounds=(0.01, 0.20)):
    toolbox = base.Toolbox()
    
    if mode == 'global':
        toolbox.register("tsr", random.uniform, *tsr_bounds)
        toolbox.register("spacing", random.uniform, *spacing_bounds)
        toolbox.register("individual", tools.initCycle, creator.Individual, 
                         (toolbox.tsr, toolbox.spacing), n=1)
    elif mode == 'tsr':
        toolbox.register("spacing", random.uniform, *spacing_bounds)
        toolbox.register("individual", tools.initRepeat, creator.Individual, 
                         toolbox.spacing, n=1)
    elif mode == 'spacing':
        toolbox.register("tsr", random.uniform, *tsr_bounds)
        toolbox.register("individual", tools.initRepeat, creator.Individual, 
                         toolbox.tsr, n=1)

    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda ind: evaluate(
        (fixed_value, ind[0]) if mode == 'tsr' else (ind[0], fixed_value) if mode == 'spacing' else ind,
        models, features
    ))
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selNSGA2)
    
    # 运行算法
    pop = toolbox.population(n=50)
    pareto_front = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)
    
    pop, _ = algorithms.eaMuPlusLambda(pop, toolbox,
                                      mu=50, lambda_=100,
                                      cxpb=0.7, mutpb=0.3,
                                      ngen=10, stats=stats,
                                      halloffame=pareto_front)
    
    # 从帕累托前沿选择三种解
    selected = select_pareto_solutions(pareto_front.items)
    
    # 格式化解数据
    results = []
    for criterion, ind in selected:
        if mode == 'tsr':
            tsr = fixed_value
            spacing = ind[0]
        elif mode == 'spacing':
            tsr = ind[0]
            spacing = fixed_value
        else:
            tsr, spacing = ind
            
        # 强制参数在有效范围内
        tsr = np.clip(tsr, *tsr_bounds)
        spacing = np.clip(spacing, *spacing_bounds)
        
        # 计算目标值
        power, thrust = evaluate((tsr, spacing), models, features)
        results.append((criterion, tsr, spacing, power, thrust))
    
    return results

# ------------------------- 优化任务 -------------------------
def run_optimization(models, features):
    """执行全部优化任务并保存三种结果"""
    # 任务一：固定TSR优化间距比
    task1 = []
    for tsr in np.arange(4, 11.1, 1.0):
        tsr = round(tsr, 1)
        print(f"\n任务一：优化TSR={tsr}...")
        solutions = optimize_parameters(models, features, 'tsr', fixed_value=tsr,
                                      tsr_bounds=(tsr, tsr),  # 固定TSR
                                      spacing_bounds=(0.01, 0.20))
        for criterion, _, spacing, power, thrust in solutions:
            task1.append([tsr, spacing, power, thrust, criterion])
    
    pd.DataFrame(task1, columns=['TSR', 'Spacing', 'Power', 'Thrust', 'Criterion'])\
      .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task1_results.csv", index=False)
    
    # 任务二：分区间优化TSR
    task2 = []
    for spacing in np.arange(0.01, 0.201, 0.01):
        spacing = round(spacing, 2)
        print(f"\n任务二：优化间距比={spacing}...")
        # 三个TSR区间
        for tsr_range in [(3,5), (6,8), (9,11)]:
            solutions = optimize_parameters(models, features, 'spacing', 
                                          fixed_value=spacing,
                                          tsr_bounds=tsr_range,
                                          spacing_bounds=(spacing, spacing))
            for criterion, tsr, _, power, thrust in solutions:
                task2.append([spacing, tsr_range[0], tsr_range[1], tsr, 
                            power, thrust, criterion])
    
    pd.DataFrame(task2, columns=['Spacing', 'TSR_Min', 'TSR_Max', 'Optimal_TSR',
                                'Power', 'Thrust', 'Criterion'])\
      .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task2_results.csv", index=False)
    
    # 任务三：全局优化
    print("\n任务三：全局优化...")
    task3 = []
    solutions = optimize_parameters(models, features, 'global',
                                   tsr_bounds=(4.0, 11.0),
                                   spacing_bounds=(0.01, 0.20))
    for criterion, tsr, spacing, power, thrust in solutions:
        task3.append([tsr, spacing, power, thrust, criterion])
    
    pd.DataFrame(task3, columns=['TSR', 'Spacing', 'Power', 'Thrust', 'Criterion'])\
      .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task3_global.csv", index=False)
    
    print("优化完成！共生成{}种结果".format(len(task1)+len(task2)+len(task3)))
# ------------------------- 主程序 -------------------------
def main():
    mode = input("请选择模式 (1训练 2预测 3优化): ")
    
    if mode == '1':
        data = load_data(input("数据目录: "))
        features = ['spacing_ratio', 'tsr', 'turbine', 'Time', 'sin_time', 'cos_time']
        models = {t: train_model(data, features, t) for t in ['Power', 'Thrust']}
        joblib.dump(models, input("保存路径: "))
        
    elif mode == '3':
        models = joblib.load(input("模型路径: "))
        run_optimization(models, models['Power'].feature_name_)

if __name__ == "__main__":
    main()