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
from deap import base, creator, tools, algorithms  # 添加缺失的algorithms导入

# 修复DEAP类型冲突问题
if 'FitnessMulti' in creator.__dict__:
    del creator.FitnessMulti
if 'Individual' in creator.__dict__:
    del creator.Individual

# 创建多目标适应度类型
creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))  # 最大化Power，最小化Thrust
creator.create("Individual", list, fitness=creator.FitnessMulti)

# 中文显示配置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ------------------------- 原有功能函数 -------------------------
def add_time_features(df):
    """添加时间周期性特征"""
    df['rated_rpm'] = np.where(df['turbine'] == 0, 10.59, 12.1)  # T1=10.59, T2=12.1
    df['rotor_period'] = (2 * np.pi) / (df['tsr'] * df['rated_rpm'])
    df['sin_time'] = np.sin(2 * np.pi * df['Time'] / df['rotor_period'])
    df['cos_time'] = np.cos(2 * np.pi * df['Time'] / df['rotor_period'])
    return df.drop(['rated_rpm', 'rotor_period'], axis=1)


def load_data(folder_path):
    """加载数据集"""
    df_list = []
    files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

    for file in tqdm(files, desc="加载文件"):
        try:
            match = re.match(r".*L([0-9.]+)TSR([0-9.]+)\.(T[12])\.csv", file)
            if not match:
                print(f"跳过无效文件: {file}")
                continue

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


# ------------------------- 模型训练与预测 -------------------------
def train_model(data, feature_cols, target_col):
    """训练单个模型"""
    X = data[feature_cols]
    y = data[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = lgb.LGBMRegressor(
        device='gpu',
        random_state=42
    )

    opt = BayesSearchCV(
        estimator=model,
        search_spaces={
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


def predict(models, spacing, tsr, feature_cols, output_folder):
    """执行预测"""
    time_points = np.arange(60.0566, 660.0, 0.1417)

    for t_id, t_name in [(0, 'T1'), (1, 'T2')]:
        data = pd.DataFrame({
            'Time': time_points,
            'spacing_ratio': spacing,
            'tsr': tsr,
            'turbine': t_id
        })
        data = add_time_features(data)

        result = pd.DataFrame({'Time': np.round(time_points, 4)})
        for target in models:
            result[f"{target}_{t_name}"] = models[target].predict(data[feature_cols])

        path = os.path.join(output_folder, f"L{spacing:.2f}TSR{tsr:.2f}.{t_name}.csv")
        result.to_csv(path, index=False, float_format='%.6f')
        print(f"结果已保存至 {path}")


# ------------------------- 遗传算法优化核心 -------------------------
def evaluate(params, models, features):
    """评估参数性能"""
    tsr, spacing = params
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


def optimize_parameters(models, features, mode, fixed_value=None):
    """参数优化入口"""
    # 参数范围约束
    tsr_bounds = (4.0, 11.0)
    spacing_bounds = (0.01, 0.20)

    # 初始化遗传算法
    toolbox = base.Toolbox()

    # 定义变量类型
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

    # 遗传算子配置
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
    hof = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)

    pop, log = algorithms.eaMuPlusLambda(pop, toolbox,
                                         mu=50, lambda_=100,
                                         cxpb=0.7, mutpb=0.3,
                                         ngen=30, stats=stats,
                                         halloffame=hof)

    # 提取最优解
    best = hof.items[0] if hof.items else pop[0]
    if mode == 'tsr':
        return (fixed_value, best[0])
    elif mode == 'spacing':
        return (best[0], fixed_value)
    else:
        return best


# ------------------------- 优化任务执行 -------------------------
def run_optimization(models, features):
    """执行全部优化任务"""
    # 任务一：固定TSR优化间距比
    task1 = []
    for tsr in np.arange(4, 11.1, 1.0):
        spacing = optimize_parameters(models, features, 'tsr', fixed_value=tsr)[1]
        power, thrust = evaluate((tsr, spacing), models, features)
        task1.append([tsr, spacing, power, thrust])

    pd.DataFrame(task1, columns=['TSR', 'Spacing', 'Power', 'Thrust']) \
        .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task1_results.csv", index=False)

    # 任务二：固定间距优化TSR
    task2 = []
    for spacing in np.arange(0.01, 0.201, 0.01):
        tsr = optimize_parameters(models, features, 'spacing', fixed_value=spacing)[0]
        power, thrust = evaluate((tsr, spacing), models, features)
        task2.append([spacing, tsr, power, thrust])

    pd.DataFrame(task2, columns=['Spacing', 'TSR', 'Power', 'Thrust']) \
        .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task2_results.csv", index=False)

    # 任务三：全局优化
    best_tsr, best_spacing = optimize_parameters(models, features, 'global')
    power, thrust = evaluate((best_tsr, best_spacing), models, features)
    pd.DataFrame([[best_tsr, best_spacing, power, thrust]],
                 columns=['TSR', 'Spacing', 'Power', 'Thrust']) \
        .to_csv(r"c:\Users\admin\Desktop\串列优化\LightGBM-GA\task3_global.csv", index=False)

    print("所有优化任务已完成！")



# ------------------------- 主程序 -------------------------
def main():
    print("双叶轮系统优化平台")
    mode = input("请选择模式 (1训练 2预测 3优化): ")

    if mode == '1':
        path = input("训练数据目录: ")
        data = load_data(path)
        if data is None:
            print("数据加载失败！")
            return

        features = ['spacing_ratio', 'tsr', 'turbine', 'Time', 'sin_time', 'cos_time']
        targets = ['Power', 'Thrust', 'Cp', 'Cq', 'Ct', 'WindSpeedX', 'WindSpeedY', 'WindSpeedZ']

        models = {t: train_model(data, features, t) for t in targets}
        joblib.dump(models, input("模型保存路径: "))

    elif mode == '2':
        model_path = input("模型文件路径: ")
        models = joblib.load(model_path)
        spacing = float(input("间距比 (0.01-0.20): "))
        tsr = round(float(input("叶速比 (4.0-11.0): ")), 2)
        predict(models, spacing, tsr, models['Power'].feature_name_, input("输出目录: "))

    elif mode == '3':
        models = joblib.load(input("模型文件路径: "))
        run_optimization(models, models['Power'].feature_name_)

    else:
        print("无效输入")


if __name__ == "__main__":
    main()