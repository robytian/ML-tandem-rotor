import pandas as pd
import numpy as np
import re
import os
import joblib
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from tqdm import tqdm
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def add_time_features(df):
    """添加时间周期性特征（动态转速基数）"""
    df['rated_rpm'] = np.where(df['turbine'] == 0, 10.59, 12.1)  # T1=10.59, T2=12.1
    df['rotor_period'] = (2 * np.pi) / (df['tsr'] * df['rated_rpm'])
    df['sin_time'] = np.sin(2 * np.pi * df['Time'] / df['rotor_period'])
    df['cos_time'] = np.cos(2 * np.pi * df['Time'] / df['rotor_period'])
    return df.drop(['rated_rpm', 'rotor_period'], axis=1)

def load_data(folder_path):
    """加载双叶轮数据集"""
    df_list = []
    files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    
    for file in tqdm(files, desc="加载文件"):
        try:
            # 修改正则表达式允许小数
            match = re.match(r".*L([0-9.]+)TSR([0-9.]+)\.(T[12])\.csv", file)  # ← 修改这里
            if not match:
                print(f"跳过无效文件: {file}")
                continue
                
            spacing = float(match.group(1))
            tsr = round(float(match.group(2)), 2)  # ← 添加round处理  # 修改这里
            turbine = 0 if match.group(3) == 'T1' else 1
            
            # 加载数据
            data = pd.read_csv(os.path.join(folder_path, file))
            
            # 添加特征
            data['spacing_ratio'] = spacing
            data['tsr'] = tsr
            data['turbine'] = turbine
            
            # 时间过滤（根据实际需要调整）
            data = data[(data['Time'] >= 60.0) & (data['Time'] <= 660.0)]
            
            # 添加时间特征
            data = add_time_features(data)
            
            df_list.append(data)
            
        except Exception as e:
            print(f"加载 {file} 失败: {str(e)}")
    
    if not df_list:
        raise ValueError("未加载到有效数据，请检查文件路径和格式")
        
    return pd.concat(df_list, ignore_index=True)

def train_and_evaluate_model(data, feature_cols, target_col):
    """训练单个目标模型"""
    X = data[feature_cols]
    y = data[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 贝叶斯优化参数空间
    param_space = {
        'n_estimators': Integer(100, 1000),
        'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
        'max_depth': Integer(3, 12),
        'num_leaves': Integer(20, 150),
        'subsample': Real(0.6, 1.0),
        'colsample_bytree': Real(0.6, 1.0)
    }
    
    # 配置LightGBM
    model = lgb.LGBMRegressor(
        random_state=42,
        device='gpu',
        gpu_platform_id=0,
        gpu_device_id=0
    )
    
    # 贝叶斯搜索
    opt = BayesSearchCV(
        estimator=model,
        search_spaces=param_space,
        n_iter=50,
        cv=3,
        n_jobs=-1,
        verbose=1
    )
    
    opt.fit(X_train, y_train)
    
    # 评估
    best_model = opt.best_estimator_
    y_pred = best_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"{target_col} 模型评估:")
    print(f"R²: {r2:.4f}")
    print(f"最佳参数: {opt.best_params_}\n")
    
    return best_model

def predict_and_save(models, spacing, tsr, feature_cols, output_folder):
    """生成预测结果"""
    # 时间序列生成（保持与原始数据一致的时间步长）
    time_points = np.arange(60.0566, 660.0, 0.1417)  # ⬅️ 固定时间步长0.1417秒
    
    for turbine_id, turbine_name in [(0, 'T1'), (1, 'T2')]:
        # 构造预测数据
        predict_data = pd.DataFrame({
            'Time': time_points,
            'spacing_ratio': spacing,
            'tsr': tsr,
            'turbine': turbine_id
        })
        
        # 添加时间特征（已根据叶轮类型自动调整转速基数）
        predict_data = add_time_features(predict_data)  # ⬅️ 动态计算周期性特征
        
        
        # 执行预测
        predictions = {}
        for target in models.keys():
            predictions[target] = models[target].predict(predict_data[feature_cols])
        
        # 构建结果数据框
        result_df = pd.DataFrame({
            'Time': np.round(time_points, 4),
            **{f"{target}_{turbine_name}": predictions[target] for target in models.keys()}
        })
        
        # 保存文件
        filename = f"L{spacing:.2f}TSR{tsr:.2f}.{turbine_name}.csv"  # ← 添加:.2f格式化  # 修改这里
        save_path = os.path.join(output_folder, filename)
        result_df.to_csv(save_path, index=False, float_format='%.6f')
        print(f"已保存预测结果: {save_path}")

def train_mode():
    """训练模式主流程"""
    folder_path = input("请输入数据文件夹路径: ")
    if not os.path.exists(folder_path):
        raise FileNotFoundError("指定路径不存在")
    
    # 加载数据
    df = load_data(folder_path)
    print("\n数据加载完成，统计摘要:")
    print(df.describe())
    
    # 定义特征和目标
    feature_cols = ['spacing_ratio', 'tsr', 'turbine', 'Time', 'sin_time', 'cos_time']
    target_cols = [
        'Cp', 'Cq', 'Ct', 
        'Thrust', 'Torque', 'Power',
        'WindSpeedX', 'WindSpeedY', 'WindSpeedZ'
    ]
    
    # 训练模型
    models = {}
    for target in target_cols:
        print(f"\n开始训练 {target} 模型...")
        models[target] = train_and_evaluate_model(df, feature_cols, target)
    
    # 保存模型
    model_save_path = input("请输入模型保存路径（例如 models.pkl）: ")
    joblib.dump({'models': models, 'features': feature_cols}, model_save_path)
    print(f"模型已保存至 {model_save_path}")
    
    # 预测流程
    while True:
        if input("\n是否立即进行预测？(y/n): ").lower() != 'y':
            break
            
        try:
            spacing = float(input("输入间距比 (0.01-0.20): "))
            tsr = round(float(input("输入叶速比 (如4.00-11.00): ")), 2)
            output_folder = input("输入结果保存目录: ")
            
            os.makedirs(output_folder, exist_ok=True)
            predict_and_save(models, spacing, tsr, feature_cols, output_folder)
            
        except Exception as e:
            print(f"预测出错: {str(e)}")

def predict_mode():
    """预测模式"""
    model_path = input("请输入模型路径: ")
    data = joblib.load(model_path)
    models = data['models']
    feature_cols = data['features']
    
    output_folder = input("请输入结果保存目录: ")
    os.makedirs(output_folder, exist_ok=True)
    
    while True:
        try:
            spacing = float(input("输入间距比 (0.01-0.20): "))
            tsr = round(float(input("输入叶速比 (如4.00-11.00): ")), 2)
            
            predict_and_save(models, spacing, tsr, feature_cols, output_folder)
            
            if input("继续预测？(y/n): ").lower() != 'y':
                break
                
        except Exception as e:
            print(f"预测出错: {str(e)}")

def main():
    print("双叶轮风力机性能预测系统")
    print("1. 训练新模型")
    print("2. 使用现有模型预测")
    choice = input("请选择模式 (1/2): ")
    
    if choice == '1':
        train_mode()
    elif choice == '2':
        predict_mode()
    else:
        print("无效选择")

if __name__ == "__main__":
    main()