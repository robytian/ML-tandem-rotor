import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
import random
import os
import joblib
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from skopt import BayesSearchCV
from skopt.space import Real, Integer

# 修复DEAP类型警告的解决方案
from deap import base, creator, tools

# 清除可能存在的旧定义
if 'FitnessMin' in creator.__dict__:
    del creator.FitnessMin
if 'Individual' in creator.__dict__:
    del creator.Individual

# 创建必要的DEAP类型
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
creator.create("Individual", list, fitness=creator.FitnessMin)

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def add_time_features(df):
    """添加时间相关特征（仅保留周期性特征）"""
    df['sin_time'] = np.sin(2 * np.pi * df['Time'] / 4000)
    df['cos_time'] = np.cos(2 * np.pi * df['Time'] / 4000)
    return df


def load_data(folder_path):
    """从文件夹中加载并预处理数据（已更新列名）"""
    df_list = []
    files = os.listdir(folder_path)

    for file in tqdm(files, desc="加载数据"):
        if not file.endswith('.csv'):  # 跳过非CSV文件
            print(f"跳过非CSV文件: {file}")
            continue

        try:
            parts = file.replace('.csv', '').split('_')
            if len(parts) != 4:
                print(f"跳过文件 {file}: 文件名格式不正确")
                continue

            rope_length = float(parts[1])
            rope_diameter = float(parts[2])
            rope_density = float(parts[3])

            data = pd.read_csv(os.path.join(folder_path, file),
                               skiprows=1,
                               sep=',',
                               names=[
                                   'Time',
                                   'TENLINE1', 'TENLINE2', 'TENLINE3',
                                   'TENLINE4', 'TENLINE5', 'TENLINE6',
                                   'PtfmRoll', 'PtfmPitch', 'PtfmYaw'
                               ])

            data = data[(data['Time'] >= 1000) & (data['Time'] <= 3000)]

            data['rope_length'] = rope_length
            data['rope_diameter'] = rope_diameter
            data['rope_density'] = rope_density

            data = add_time_features(data)

            df_list.append(data)

            print(f"成功加载文件 {file}，形状: {data.shape}")

        except Exception as e:
            print(f"处理文件 {file} 时出错: {str(e)}")

    if not df_list:
        raise ValueError("没有成功加载任何数据。请检查文件路径和文件格式。")

    df = pd.concat(df_list, ignore_index=True)
    df = df.dropna()
    print(f"最终数据集形状: {df.shape}")
    return df


def train_and_evaluate_model(data, feature_cols, target_col):
    X = data[feature_cols]
    y = data[target_col]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    param_space = {
        'n_estimators': Integer(100, 500),
        'learning_rate': Real(0.01, 0.2, prior='log-uniform'),
        'max_depth': Integer(3, 10),
        'num_leaves': Integer(20, 100),
    }

    # 添加GPU支持
    base_model = lgb.LGBMRegressor(
        random_state=42,
        device='gpu',  # 使用GPU
        gpu_platform_id=0,  # 平台ID，通常为0
        gpu_device_id=0  # 设备ID，如果有多个GPU，可以选择不同的ID
    )

    bayes_search = BayesSearchCV(
        base_model,
        param_space,
        n_iter=30,  # 可以适当增加迭代次数，因为每次迭代更快了
        cv=[(np.arange(X_train.shape[0]), np.arange(X_train.shape[0], X.shape[0]))],  # 使用固定的训练-验证集分割
        n_jobs=-1,
        verbose=1,
        scoring='neg_mean_squared_error'
    )

    bayes_search.fit(X, y)  # 使用全部数据，BayesSearchCV 会根据上面定义的 cv 进行分割

    best_model = bayes_search.best_estimator_

    y_pred = best_model.predict(X_val)
    r2 = r2_score(y_val, y_pred)
    print(f"{target_col}评估结果 | R²: {r2:.4f}")
    print(f"最佳参数: {bayes_search.best_params_}")

    return best_model


def predict_and_save(models, static_features, feature_cols, output_folder):
    # 生成时间序列（保持原始精度）
    total_points = int((3000 - 1000) / 0.05) + 1
    time_series = np.linspace(1000, 3000, num=total_points)

    # 创建预测数据
    static_data = pd.DataFrame([static_features] * total_points)
    static_data['Time'] = time_series
    static_data = add_time_features(static_data)

    # 进行预测
    predictions = {}
    for target in models.keys():
        predictions[target] = models[target].predict(static_data[feature_cols])

    # 构建结果DataFrame
    result_df = pd.DataFrame({
        'Time': np.round(time_series, 2),  # 仅时间列保留2位小数
        **{col: predictions[col] for col in [
            'TENLINE1', 'TENLINE2', 'TENLINE3',
            'TENLINE4', 'TENLINE5', 'TENLINE6',
            'PtfmRoll', 'PtfmPitch', 'PtfmYaw'
        ]}
    })

    # 保存CSV（仅指定时间列的格式）
    filename = f"{static_features['rope_length']}_{static_features['rope_diameter']}_{static_features['rope_density']}.csv"
    filepath = os.path.join(output_folder, filename)

    # 单独格式化时间列
    result_df['Time'] = result_df['Time'].map('{:.2f}'.format)

    result_df.to_csv(
        filepath,
        index=False,
        float_format='%.{}f'.format(6)  # 其他列保留6位小数（可调整）
    )
    print(f"预测结果已保存至: {filepath}")


def save_models(models, feature_cols, output_path):
    """保存训练好的模型和特征列表"""
    model_data = {
        'models': models,
        'feature_cols': feature_cols
    }
    joblib.dump(model_data, output_path)
    print(f"模型已保存至: {output_path}")


def load_models(model_path):
    """加载保存的模型和特征列表"""
    model_data = joblib.load(model_path)
    return model_data['models'], model_data['feature_cols']


def train_mode():
    """训练模式"""
    # 获取用户输入的数据集路径
    folder_path = input("请输入训练数据集所在的文件夹路径: ")

    # 验证路径是否存在
    if not os.path.exists(folder_path):
        print(f"错误: 路径 '{folder_path}' 不存在!")
        return

    model_save_path = input("请输入模型保存路径(包含文件名，如 model.pkl): ")
    model_dir = os.path.dirname(model_save_path)
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)

    try:
        df = load_data(folder_path)
    except Exception as e:
        print(str(e))
        return

    static_cols = ['rope_length', 'rope_diameter', 'rope_density']
    time_feature_cols = ['Time', 'sin_time', 'cos_time']
    feature_cols = time_feature_cols + static_cols
    target_cols = [
        'TENLINE1', 'TENLINE2', 'TENLINE3',
        'TENLINE4', 'TENLINE5', 'TENLINE6',
        'PtfmRoll', 'PtfmPitch', 'PtfmYaw'
    ]

    print("开始训练模型...")
    models = {target: train_and_evaluate_model(df, feature_cols, target)
              for target in target_cols}

    # 保存模型
    save_models(models, feature_cols, model_save_path)

    # 询问是否进行预测
    while True:
        predict_now = input("是否要进行预测? (y/n): ").lower()
        if predict_now == 'n':
            break
        elif predict_now == 'y':
            try:
                output_folder = input("请输入预测结果保存的文件夹路径: ")
                os.makedirs(output_folder, exist_ok=True)

                rope_density = float(input("请输入线性密度: "))
                rope_length = float(input("请输入缆绳长度: "))
                rope_diameter = float(input("请输入缆绳直径: "))

                static_features = {
                    'rope_length': rope_length,
                    'rope_diameter': rope_diameter,
                    'rope_density': rope_density
                }

                predict_and_save(models, static_features, feature_cols, output_folder)
            except ValueError:
                print("输入无效，请确保输入的是数字。")
        else:
            print("无效的输入，请输入 'y' 或 'n'。")


def predict_mode():
    """预测模式"""
    # 获取用户输入的模型路径
    model_path = input("请输入训练好的模型文件路径: ")

    # 验证路径是否存在
    if not os.path.exists(model_path):
        print(f"错误: 文件 '{model_path}' 不存在!")
        return

    output_folder = input("请输入预测结果保存的文件夹路径: ")
    os.makedirs(output_folder, exist_ok=True)

    try:
        # 加载模型
        models, feature_cols = load_models(model_path)
        print("模型加载成功!")

        # 循环进行预测
        while True:
            try:
                rope_density = float(input("请输入线性密度: "))
                rope_length = float(input("请输入缆绳长度: "))
                rope_diameter = float(input("请输入缆绳直径: "))

                static_features = {
                    'rope_length': rope_length,
                    'rope_diameter': rope_diameter,
                    'rope_density': rope_density
                }

                predict_and_save(models, static_features, feature_cols, output_folder)

                continue_predict = input("是否继续预测? (y/n): ").lower()
                if continue_predict != 'y':
                    break
            except ValueError:
                print("输入无效，请确保输入的是数字。")
    except Exception as e:
        print(f"预测过程中出错: {str(e)}")


def genetic_algorithm_mode():
    """遗传算法参数优化模式（修复版）"""
    print("\n===== 遗传算法参数优化 =====")
    print("基于训练模型寻找最优的缆绳参数组合")

    # 加载已训练的模型
    model_path = input("请输入训练好的模型文件路径: ")
    if not os.path.exists(model_path):
        print(f"错误: 文件 '{model_path}' 不存在!")
        return

    try:
        models, feature_cols = load_models(model_path)
        print("模型加载成功!")
    except Exception as e:
        print(f"加载模型失败: {str(e)}")
        return

    # 算法参数设置
    population_size = 50
    generations = 50
    crossover_rate = 0.8
    mutation_rate = 0.2

    # 参数范围（单位：米，千克/立方米）
    param_ranges = {
        'length': (590.0, 610.0),  # 单位：米
        'diameter': (0.115, 0.160),  # 单位：米
        'density': (155.0, 200.0)  # 单位：kg/m³
    }

    # 约束条件
    max_platform_angle = 10.0  # 最大平台运动角度（度）

    # 初始化种群
    population = initialize_population(population_size, param_ranges)

    # 初始化最佳解（重要修复！）
    best_solution = population[0].copy()  # 初始化为第一个个体
    best_fitness = float('inf')
    best_fitness_history = []

    print("\n开始优化过程...")
    for gen in range(generations):
        valid_solutions = []
        fitnesses = []

        for individual in population:
            fitness = evaluate_individual(
                individual,
                models,
                feature_cols,
                max_platform_angle  # 只传递角度约束
            )

            # 记录有效解
            if fitness != float('inf'):
                valid_solutions.append((individual, fitness))

            fitnesses.append(fitness)

        # 更新最佳解（仅在有效解中寻找）
        if valid_solutions:
            current_best = min(valid_solutions, key=lambda x: x[1])
            if current_best[1] < best_fitness:
                best_fitness = current_best[1]
                best_solution = current_best[0].copy()

        best_fitness_history.append(best_fitness)

        # 输出进度
        if gen % 5 == 0 or gen == generations - 1:
            print(
                f"代数 {gen + 1}/{generations} | 最佳质量: {best_fitness if best_fitness != float('inf') else '无有效解'} kg")

        # 进化操作
        selected = selection(population, fitnesses, population_size)
        offspring = crossover_operation(selected, crossover_rate)
        population = mutation_operation(offspring, mutation_rate, param_ranges)

    # 结果验证（重要修复！）
    if best_fitness == float('inf'):
        print("\n警告：未找到满足约束条件的解！")
        return

    # 输出最终结果
    print("\n===== 优化完成 =====")
    print(f"最优参数组合:")
    print(f"缆绳长度: {best_solution[0]:.2f} m")
    print(f"缆绳直径: {best_solution[1]:.4f} m")
    print(f"线性密度: {best_solution[2]:.2f} kg/m³")
    print(f"预测质量: {best_fitness:.2f} kg")

    # 保存结果
    save_optimization_result(best_solution, best_fitness_history)

    return best_solution


def initialize_population(size, param_ranges):
    """初始化种群"""
    population = []
    for _ in range(size):
        individual = [
            random.uniform(*param_ranges['length']),
            random.uniform(*param_ranges['diameter']),
            random.uniform(*param_ranges['density'])
        ]
        population.append(individual)
    return population


def evaluate_individual(individual, models, feature_cols, max_angle):
    """评估个体适应度（带动态张力约束）"""
    length, diameter, density = individual

    try:
        # 生成预测数据
        static_features = {
            'rope_length': length,
            'rope_diameter': diameter,
            'rope_density': density
        }

        # 执行预测
        total_points = int((3000 - 1000) / 0.05) + 1
        time_series = np.linspace(1000, 3000, num=total_points)
        static_data = pd.DataFrame([static_features] * total_points)
        static_data['Time'] = np.round(time_series, 2)

        #添加时间特征
        static_data = add_time_features(static_data)

        # 获取预测结果
        predictions = {}
        for target in models.keys():
            predictions[target] = models[target].predict(static_data[feature_cols])

        # 调试输出（采样部分数据）
        sample_idx = np.random.randint(0, len(predictions['PtfmRoll']))
        sample_roll = predictions['PtfmRoll'][sample_idx]
        sample_tension = predictions['TENLINE1'][sample_idx]

        # 检查约束条件
        max_roll = np.max(np.abs(predictions['PtfmRoll']))
        max_pitch = np.max(np.abs(predictions['PtfmPitch']))
        max_yaw = np.max(np.abs(predictions['PtfmYaw']))
        platform_angle = max(max_roll, max_pitch, max_yaw)

        tensions = [np.max(predictions[f'TENLINE{i}']) for i in range(1, 7)]
        max_line_tension = np.max(tensions)  # 单位：N

        # 动态计算张力约束（根据R3S规范）
        d_mm = diameter * 1000  # 将直径转换为毫米
        break_load = 0.0149 * (d_mm ** 2) * (44 - 0.08 * d_mm)  # 单位：kN
        allowed_tension = (break_load * 1000) / 1.67  # 转换为牛并考虑安全系数

        # 调试输出
        print(f"\n参数: {individual}")
        print(f"Break Load计算: d={diameter:.4f}m({d_mm:.1f}mm) → {break_load:.2f}kN")
        print(f"最大平台角度: {platform_angle:.2f}° (阈值: {max_angle}°)")
        print(f"最大系泊张力: {max_line_tension / 1000:.2f}kN (允许值: {allowed_tension / 1000:.2f}kN)")
        print(f"采样点 - 横摇角度: {sample_roll:.2f}°, 系泊张力: {sample_tension:.2f}kN")

        # 计算质量（优化目标）
        mass = length * np.pi * ((diameter / 2) ** 2) * density

        # 违反约束惩罚
        if platform_angle > max_angle or max_line_tension > allowed_tension:
            print("-> 违反约束！")
            return float('inf')

        print(f"-> 有效解，质量: {mass:.2f}kg")
        return mass

    except Exception as e:
        print(f"评估失败: {str(e)}")
        return float('inf')


def selection(population, fitnesses, size):
    """锦标赛选择"""
    selected = []
    for _ in range(size):
        candidates = random.sample(range(len(population)), k=3)
        winner = min(candidates, key=lambda x: fitnesses[x])
        selected.append(population[winner].copy())
    return selected


def crossover_operation(population, rate):
    """算术交叉"""
    offspring = []
    for i in range(0, len(population), 2):
        if i + 1 >= len(population):
            offspring.append(population[i])
            break

        if random.random() < rate:
            alpha = random.random()
            parent1 = population[i]
            parent2 = population[i + 1]

            child1 = [alpha * p1 + (1 - alpha) * p2 for p1, p2 in zip(parent1, parent2)]
            child2 = [(1 - alpha) * p1 + alpha * p2 for p1, p2 in zip(parent1, parent2)]
            offspring.extend([child1, child2])
        else:
            offspring.extend([population[i], population[i + 1]])
    return offspring


def mutation_operation(population, rate, param_ranges):
    """改进的变异操作，直径参数使用绝对变异"""
    mutated_pop = []
    param_config = {
        'length': {'type': 'relative', 'sigma': 0.02},  # 长度使用2%相对变异
        'diameter': {'type': 'absolute', 'sigma': 0.005},  # 直径使用0.005m绝对变异
        'density': {'type': 'relative', 'sigma': 0.03}  # 密度使用3%相对变异
    }
    param_keys = ['length', 'diameter', 'density']

    for ind in population:
        new_ind = ind.copy()
        for i in range(3):
            if random.random() < rate:
                param_name = param_keys[i]
                cfg = param_config[param_name]

                if cfg['type'] == 'relative':
                    # 相对变异：基于当前值的百分比变化
                    delta = random.gauss(0, cfg['sigma'])
                    new_val = new_ind[i] * (1 + delta)
                else:
                    # 绝对变异：基于固定数值变化
                    delta = random.gauss(0, cfg['sigma'])
                    new_val = new_ind[i] + delta

                # 确保在参数范围内
                new_val = np.clip(new_val, *param_ranges[param_name])
                new_ind[i] = new_val

        mutated_pop.append(new_ind)
    return mutated_pop


def save_optimization_result(solution, history):
    """保存优化结果（修复绘图问题）"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"无法导入matplotlib: {str(e)}")
        return

    # 保存参数
    with open("best_parameters.txt", "w") as f:
        f.write(f"缆绳长度: {solution[0]:.2f} m\n")
        f.write(f"缆绳直径: {solution[1]:.4f} m\n")
        f.write(f"线性密度: {solution[2]:.2f} kg/m³\n")
        f.write(f"预测质量: {solution[0] * np.pi * (solution[1] ** 2) * solution[2]:.2f} kg\n")

    # 保存优化曲线
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(history, 'b-', linewidth=2)
        plt.title("遗传算法优化过程")
        plt.xlabel("迭代代数")
        plt.ylabel("最优质量 (kg)")
        plt.grid(True)
        plt.savefig("optimization_history.png")
        plt.close()
        print("结果已保存至 best_parameters.txt 和 optimization_history.png")
    except Exception as e:
        print(f"保存结果失败: {str(e)}")


# ---------------------------- 更新主菜单 ----------------------------
def main():
    print("=" * 50)
    print("缆绳动力学模型训练与预测系统")
    print("=" * 50)
    print("1. 训练模式 - 训练新模型并可选择性预测")
    print("2. 预测模式 - 使用已训练的模型进行预测")
    print("3. 参数优化 - 使用遗传算法寻找最优参数")
    print("=" * 50)

    choice = input("请选择模式 (1/2/3): ")

    if choice == '1':
        train_mode()
    elif choice == '2':
        predict_mode()
    elif choice == '3':
        genetic_algorithm_mode()
    else:
        print("无效的选择，请输入 1、2 或 3。")


if __name__ == '__main__':
    main()