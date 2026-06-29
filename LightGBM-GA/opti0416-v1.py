import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import joblib
import re
from tqdm import tqdm
from skopt import BayesSearchCV
from skopt.space import Real, Integer
import warnings

# 获取脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 常量定义
TURBINE_DIAMETERS = {'T1': 284.0, 'T2': 126.0}  # 单位：米
TURBULENCE_INTENSITY = 0.1  # 湍流度
MODEL_FILE = os.path.join(SCRIPT_DIR, 'turbine_model.pkl')  # 保存在脚本目录
TARGET_COLS = ['Cp', 'Cq', 'Ct', 'Thrust', 'Torque', 'Power']

# 全局设置
warnings.filterwarnings("ignore")  # 关闭所有警告
os.environ['LIGHTGBM_VERBOSITY'] = '0'  # 关闭LightGBM日志

def parse_filename(filename):
    """改进的文件名解析函数，适配22_5MWL0.02TSR5.T2.csv格式"""
    try:
        basename = os.path.splitext(filename)[0]
        
        # 使用正则表达式匹配
        pattern = r'^(\d+)_5MWL(\d+\.\d+)TSR(\d+)\.(T[12])$'
        match = re.match(pattern, basename)
        
        if not match:
            raise ValueError(f"文件名格式不匹配: {filename}")
            
        spacing_ratio = float(match.group(2))
        tsr = float(match.group(3))
        turbine = match.group(4)
        
        return round(spacing_ratio, 2), round(tsr, 2), turbine
        
    except Exception as e:
        print(f"解析失败 {filename}: {str(e)}")
        return None, None, None

def load_and_preprocess_data(data_folder):
    """加载并预处理数据"""
    all_data = []
    loaded_files = 0
    
    for file_name in tqdm([f for f in os.listdir(data_folder) if f.endswith('.csv')], desc="加载文件"):
        file_path = os.path.join(data_folder, file_name)
        try:
            # 读取CSV文件
            df = pd.read_csv(file_path)
            
            # 从文件名提取参数
            spacing_ratio, tsr, turbine = parse_filename(file_name)
            if spacing_ratio is None:
                continue
                
            # 添加静态参数
            df['SpacingRatio'] = spacing_ratio
            df['TSR_param'] = tsr
            df['Turbine'] = turbine
            df['TurbineDiameter'] = TURBINE_DIAMETERS[turbine]
            df['TurbulenceIntensity'] = TURBULENCE_INTENSITY
            df['AbsoluteSpacing'] = spacing_ratio * TURBINE_DIAMETERS['T1']
            
            all_data.append(df)
            loaded_files += 1
            
        except Exception as e:
            print(f"处理文件 {file_name} 失败: {e}")
            continue
    
    if loaded_files == 0:
        raise ValueError("没有成功加载任何 CSV 文件")
        
    data = pd.concat(all_data, ignore_index=True)
    
    # 验证必要列
    required_columns = ['Time'] + TARGET_COLS + ['WindSpeedX', 'WindSpeedY', 'WindSpeedZ', 'TSR']
    missing_cols = [col for col in required_columns if col not in data.columns]
    if missing_cols:
        raise KeyError(f"数据缺少必要列: {missing_cols}")
    
    # 特征工程
    data['Time_hour'] = data['Time'] / 3600
    data['TSR_Spacing'] = data['TSR_param'] * data['SpacingRatio']
    data['TSR_Diameter'] = data['TSR_param'] * data['TurbineDiameter']
    data['TurbulenceEffect'] = data['TurbulenceIntensity'] * data['WindSpeedX']
    data['Turbine'] = data['Turbine'].map({'T1': 0, 'T2': 1})
    
    return data

def train_and_save_models(data, model_file=MODEL_FILE):
    """训练并保存模型（使用CPU）"""
    feature_cols = [
        'SpacingRatio', 'TSR_param', 'Turbine',
        'TurbineDiameter', 'TurbulenceIntensity', 'AbsoluteSpacing',
        'Time_hour', 'TSR_Spacing', 'TSR_Diameter', 'TurbulenceEffect'
    ]
    
    # 验证所有特征列都存在
    missing_features = [col for col in feature_cols if col not in data.columns]
    if missing_features:
        raise KeyError(f"缺少必要特征列: {missing_features}")
    
    param_space = {
        'n_estimators': Integer(100, 1000),
        'learning_rate': Real(0.001, 0.1, prior='log-uniform'),
        'max_depth': Integer(3, 15),
        'num_leaves': Integer(20, 200),
        'min_child_samples': Integer(5, 50),
        'subsample': Real(0.6, 1.0),
        'colsample_bytree': Real(0.6, 1.0)
    }
    
    models = {}
    for target in tqdm(TARGET_COLS, desc="训练模型"):
        X = data[feature_cols]
        y = data[target]
        
        opt = BayesSearchCV(
            estimator=lgb.LGBMRegressor(
                random_state=42,
                device='cpu',  # 强制使用CPU
                verbose=-1,     # 关闭训练日志
                n_jobs=-1      # 使用所有CPU核心
            ),
            search_spaces=param_space,
            n_iter=30,
            cv=3,
            n_jobs=1,  # 设为1以避免与LightGBM的n_jobs冲突
            verbose=0
        )
        opt.fit(X, y)
        models[target] = opt.best_estimator_
    
    # 保存模型和特征列
    joblib.dump({'models': models, 'features': feature_cols}, model_file)
    print(f"\n模型已保存到 {os.path.abspath(model_file)}")
    return models, feature_cols

def load_models(model_file=MODEL_FILE):
    """加载已保存的模型"""
    if not os.path.exists(model_file):
        return None, None
    
    saved_data = joblib.load(model_file)
    return saved_data['models'], saved_data['features']

def interactive_predict(models, feature_cols):
    """交互式预测"""
    while True:
        print("\n" + "="*50)
        print("风机串列优化预测系统")
        print("="*50)
        
        try:
            spacing = float(input("请输入间距比(如0.02): "))
            tsr = float(input("请输入叶尖速比TSR(如7.5): "))
            # 输出到脚本目录下的output文件夹
            output_dir = os.path.join(SCRIPT_DIR, "output")
            
            os.makedirs(output_dir, exist_ok=True)
            time_points = np.arange(60.0566, 660.0, 0.1417)
            
            for turbine in ['T1', 'T2']:
                X_pred = pd.DataFrame({
                    'Time_hour': time_points / 3600,
                    'SpacingRatio': spacing,
                    'TSR_param': tsr,
                    'Turbine': 0 if turbine == 'T1' else 1,
                    'TurbineDiameter': TURBINE_DIAMETERS[turbine],
                    'TurbulenceIntensity': TURBULENCE_INTENSITY,
                    'AbsoluteSpacing': spacing * TURBINE_DIAMETERS['T1'],
                    'TSR_Spacing': spacing * tsr,
                    'TSR_Diameter': tsr * TURBINE_DIAMETERS[turbine],
                    'TurbulenceEffect': TURBULENCE_INTENSITY * 10.0
                })
                
                results = pd.DataFrame({'Time': time_points})
                for target, model in models.items():
                    results[target] = model.predict(X_pred[feature_cols])
                
                # 添加参数信息
                results['SpacingRatio'] = spacing
                results['TSR'] = tsr
                results['Turbine'] = turbine
                
                filename = f"L{spacing:.2f}_TSR{tsr:.2f}_{turbine}.csv"
                results.to_csv(
                    os.path.join(output_dir, filename), 
                    index=False,
                    float_format="%.6f"
                )
                print(f"生成预测文件: {os.path.abspath(os.path.join(output_dir, filename))}")
            
            cont = input("\n继续预测？(y/n): ").lower()
            if cont != 'y':
                break
                
        except ValueError as e:
            print(f"输入错误: {e}")
        except Exception as e:
            print(f"预测出错: {e}")

def main():
    # 尝试加载已有模型
    models, feature_cols = load_models()
    
    if models is None:
        print("未找到已训练模型，开始训练新模型...")
        data_folder = input("请输入数据目录路径: ").strip()
        if not os.path.exists(data_folder):
            raise FileNotFoundError(f"目录不存在: {data_folder}")
        
        try:
            data = load_and_preprocess_data(data_folder)
            models, feature_cols = train_and_save_models(data)
        except Exception as e:
            print(f"模型训练失败: {e}")
            return
    
    # 进入交互预测模式
    interactive_predict(models, feature_cols)

if __name__ == '__main__':
    main()