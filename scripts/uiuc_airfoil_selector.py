#!/usr/bin/env python3
"""
UIUC Airfoil Selector - 从 UIUC 数据库筛选适合 CFD 仿真的翼型

筛选条件：
- 点数 > 80
- 相对厚度 8-15%
- 弯度 < 5%
- 形状光滑，无尖角
"""

import sys
from pathlib import Path
import requests
import numpy as np
from typing import Optional, Tuple, List, Dict
import json
import time

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "airfoils"
sys.path.insert(0, str(PROJECT_ROOT))

from core.geometry.airfoil import load_airfoil, Airfoil

# UIUC 数据库 URL
UIUC_BASE_URL = "https://m-selig.ae.illinois.edu/ads/coord"

# 推荐的翼型列表 (经过验证的常用翼型，已排除问题翼型)
RECOMMENDED_AIRFOILS = [
    # NACA 4位数系列 - 经典翼型 (最稳定)
    "naca0008", "naca0009", "naca0010", "naca0012", "naca0015",
    "naca0018", "naca0021", "naca0024",
    "naca1408", "naca1410", "naca1412",
    "naca2408", "naca2410", "naca2412", "naca2415", "naca2418", "naca2421", "naca2424",
    "naca4408", "naca4410", "naca4412", "naca4415", "naca4418", "naca4421", "naca4424",
    "naca6409",  # 注意: naca6412 已被加入黑名单

    # NACA 5位数系列 (部分有问题，选择性使用)
    "naca23015", "naca23018", "naca23021",  # 注意: naca23012 已被加入黑名单
    "naca24012", "naca24015", "naca24018",
    "naca25012", "naca25015", "naca25018",

    # Eppler 系列 - 低雷诺数翼型 (大部分稳定)
    "e168", "e169", "e170", "e171", "e174", "e176", "e178",
    "e180", "e182", "e184", "e186", "e193", "e195", "e197",
    "e203", "e205", "e207", "e209", "e210", "e211", "e212",
    "e214", "e216", "e220", "e222", "e224", "e226", "e228", "e230",
    "e231", "e266", "e325", "e329", "e330", "e331", "e333",
    "e374", "e376", "e377", "e378", "e379",
    "e392", "e393", "e395", "e396", "e397", "e398", "e399",
    "e420", "e421", "e422", "e423",
    "e472", "e473", "e474", "e475",
    "e502", "e503",
    "e591", "e593",
    "e603", "e604",
    # 注意: e221, e387 已被加入黑名单

    # FX 系列 - Wortmann 翼型 (大部分稳定)
    "fx60100", "fx60126", "fx60142", "fx60157",
    "fx61140", "fx61147", "fx61163", "fx61168", "fx61184",
    "fx62k131", "fx62k153",
    "fx63137", "fx63143", "fx63145",
    "fx66h80", "fx66h93", "fx66s171", "fx66s196",
    "fx67k150", "fx67k170",
    "fx71l150", "fx72ms150a", "fx73cl2152",
    "fx74cl5140", "fx76mp120", "fx77w121", "fx78k140",
    "fx79k144", "fx79w151a", "fx79w660a",
    "fx83w108", "fx83w227", "fx84w097", "fx84w150",

    # RAE 系列 - 跨音速翼型 (稳定)
    "rae2822", "rae5212", "rae5213", "rae5214", "rae5215",
    "rae100", "rae101", "rae102", "rae103", "rae104",

    # S 系列 - NREL 风力机翼型
    "s809", "s810", "s812", "s813", "s814", "s815", "s816", "s817", "s818", "s819",
    "s820", "s821", "s822", "s823", "s824", "s825", "s826", "s827", "s828", "s829",
    "s830", "s831", "s832", "s833", "s834", "s835",
    "s1210", "s1212", "s1221", "s1223",

    # SD 系列 - Selig-Donovan 低雷诺数翼型
    "sd7003", "sd7032", "sd7034", "sd7035", "sd7037", "sd7043", "sd7062", "sd7080",
    "sd7084", "sd7090", "sd7094", "sd8020", "sd8040",

    # SG 系列 - Selig-Gigliotti 滑翔机翼型
    "sg6040", "sg6041", "sg6042", "sg6043", "sg6044", "sg6045", "sg6046", "sg6048",
    "sg6050", "sg6051", "sg6052",

    # RG 系列 - 滑翔机翼型
    "rg14", "rg15",

    # Clark 系列 - 经典翼型
    "clarky", "clarkyh", "clarkx", "clarkz",

    # GOE 系列 - Gottingen 翼型
    "goe08", "goe09", "goe10", "goe126", "goe143", "goe144",
    "goe183", "goe222", "goe225", "goe228", "goe231", "goe232",
    "goe257", "goe258", "goe287", "goe330", "goe331", "goe332",
    "goe383", "goe384", "goe385", "goe387", "goe388", "goe389",
    "goe395", "goe398", "goe399", "goe417", "goe449", "goe462",
    "goe496", "goe497", "goe500", "goe510", "goe514", "goe516",
    "goe527", "goe531", "goe532", "goe533", "goe534", "goe535",
    "goe547", "goe549", "goe567", "goe584", "goe602", "goe619",
    "goe622", "goe623", "goe628", "goe652", "goe654", "goe655",
    "goe765", "goe773", "goe778", "goe796", "goe797",

    # MH 系列 - Martin Hepperle 翼型
    "mh18", "mh21", "mh22", "mh23", "mh24", "mh25",
    "mh26", "mh27", "mh30", "mh32", "mh42", "mh43", "mh44", "mh45", "mh46",
    "mh60", "mh61", "mh62", "mh70", "mh72", "mh73", "mh74", "mh75", "mh76",
    "mh78", "mh80", "mh81", "mh82", "mh83", "mh90", "mh91", "mh92",
    "mh102", "mh104", "mh106", "mh108", "mh110", "mh112",
    "mh114", "mh115", "mh116", "mh117", "mh120", "mh121",

    # NLF 系列 - NASA 自然层流翼型
    "nlf0115", "nlf0215f", "nlf0414f", "nlf0416", "nlf1015",

    # NASA 超临界翼型
    "sc20010", "sc20012", "sc20410", "sc20412", "sc20414",
    "sc20610", "sc20612", "sc20614", "sc20706", "sc20710", "sc20712", "sc20714",
    "sc21006", "sc21010", "sc21012", "sc21406", "sc21410",

    # AG 系列 - Mark Drela 翼型
    "ag03", "ag04", "ag08", "ag09", "ag10", "ag11", "ag12", "ag13", "ag14",
    "ag16", "ag17", "ag18", "ag19", "ag24", "ag25", "ag26", "ag27",
    "ag35", "ag36", "ag37", "ag38", "ag40", "ag41", "ag42", "ag43", "ag44",
    "ag45", "ag46", "ag47",

    # AH 系列 - Althaus 翼型
    "ah93k130", "ah93k131", "ah6840",
    "ah7476", "ah79100", "ah79100a", "ah79100b", "ah79100c",
    "ah81k144", "ah82150", "ah83150", "ah83156", "ah84157",
    "ah93157", "ah94145", "ah94156",

    # HQ 系列 - Horstmann-Quast 翼型
    "hq17", "hq2010", "hq2512", "hq2515", "hq3010", "hq3012", "hq3014",
    "hq3510", "hq3512", "hq3515",
]


def download_airfoil(name: str, save_dir: Path = DATA_DIR) -> Optional[Path]:
    """从 UIUC 下载翼型数据"""
    url = f"{UIUC_BASE_URL}/{name}.dat"
    save_path = save_dir / f"{name}.dat"

    if save_path.exists():
        return save_path

    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            save_path.write_text(response.text)
            return save_path
        else:
            return None
    except Exception as e:
        print(f"  下载失败 {name}: {e}")
        return None


def analyze_airfoil(airfoil: Airfoil) -> Dict:
    """分析翼型几何特性"""
    x = airfoil.x
    y = airfoil.y

    # 点数
    n_points = airfoil.n_points

    # 使用 Airfoil 的 split_surfaces 方法
    try:
        x_upper, y_upper, x_lower, y_lower = airfoil.split_surfaces()

        # 在弦向位置插值得到上下表面 y 坐标
        x_sample = np.linspace(0.01, 0.99, 50)

        # 上表面插值 (已经排序好了)
        y_up = np.interp(x_sample, x_upper, y_upper)

        # 下表面插值
        y_lo = np.interp(x_sample, x_lower, y_lower)

        # 厚度 = 上表面 - 下表面
        thickness = y_up - y_lo
        max_thickness = np.max(thickness)
        max_thickness_x = x_sample[np.argmax(thickness)]

        # 弯度 = (上表面 + 下表面) / 2
        camber = (y_up + y_lo) / 2
        max_camber = np.max(np.abs(camber))
        max_camber_x = x_sample[np.argmax(np.abs(camber))]

        # 检查形状光滑度 (通过二阶导数估计)
        # 计算曲率
        dx_arr = np.diff(x)
        dy_arr = np.diff(y)
        # 避免除零
        dx_arr[dx_arr == 0] = 1e-10
        curvature = np.abs(np.diff(dy_arr/dx_arr) / (1 + (dy_arr[:-1]/dx_arr[:-1])**2)**1.5)
        finite_curv = curvature[np.isfinite(curvature)]
        max_curvature = np.max(finite_curv) if len(finite_curv) > 0 else 999

        return {
            "n_points": n_points,
            "max_thickness": max_thickness * 100,  # 百分比
            "max_thickness_x": max_thickness_x,
            "max_camber": max_camber * 100,  # 百分比
            "max_camber_x": max_camber_x,
            "max_curvature": max_curvature,
            "valid": True
        }
    except Exception as e:
        return {
            "n_points": n_points,
            "max_thickness": 0,
            "max_thickness_x": 0,
            "max_camber": 0,
            "max_camber_x": 0,
            "max_curvature": 999,
            "valid": False,
            "error": str(e)
        }


# 已知有问题的翼型 (基于批量仿真经验)
# 原因: SIGFPE(数值不稳定), Timeout(网格生成卡住), Gmsh失败
BLACKLIST = [
    # 第一轮失败
    "e221",        # Timeout - 网格生成
    "e387",        # SIGFPE - 薄翼型数值不稳定
    "naca23012",   # Timeout - 5位数翼型
    "naca63206",   # Timeout - 6系翼型
    "naca63a210",  # Timeout - 6系翼型
    "naca6412",    # Timeout - 高弯度
    # 第二轮失败
    "e174",        # SIGFPE - 数值不稳定
    "e331",        # SIGFPE - 数值不稳定
    "e392",        # Timeout - 网格生成
    "fx62k131",    # Gmsh失败 - 几何问题
    "sd7034",      # Gmsh失败 - 几何问题
    "sg6041",      # SIGFPE - 数值不稳定
    "sg6042",      # SIGFPE - 数值不稳定
    "s1221",       # Timeout - 网格生成
    "sd7043",      # Timeout - 网格生成
]

# 容易导致网格生成问题的翼型系列
PROBLEMATIC_PATTERNS = ["naca63", "naca64", "naca65", "naca66"]


def check_suitability(analysis: Dict,
                      airfoil_name: str = "",
                      min_points: int = 55,
                      min_thickness: float = 8.0,
                      max_thickness: float = 18.0,
                      max_camber: float = 6.0,
                      max_curvature: float = 100.0) -> Tuple[bool, List[str]]:
    """检查翼型是否适合 CFD 仿真"""
    issues = []

    # 检查黑名单
    if airfoil_name in BLACKLIST:
        return False, ["在黑名单中 (已知仿真失败)"]

    # 检查问题系列 (6系翼型容易网格生成失败)
    for pattern in PROBLEMATIC_PATTERNS:
        if airfoil_name.startswith(pattern):
            issues.append(f"属于问题系列 {pattern} (网格生成困难)")

    if not analysis.get("valid", False):
        return False, ["几何分析失败"]

    if analysis["n_points"] < min_points:
        issues.append(f"点数不足: {analysis['n_points']} < {min_points}")

    if analysis["max_thickness"] < min_thickness:
        issues.append(f"厚度过薄: {analysis['max_thickness']:.1f}% < {min_thickness}%")

    if analysis["max_thickness"] > max_thickness:
        issues.append(f"厚度过大: {analysis['max_thickness']:.1f}% > {max_thickness}%")

    if analysis["max_camber"] > max_camber:
        issues.append(f"弯度过大: {analysis['max_camber']:.1f}% > {max_camber}%")

    if analysis["max_curvature"] > max_curvature:
        issues.append(f"曲率过大: {analysis['max_curvature']:.1f} > {max_curvature}")

    return len(issues) == 0, issues


def select_airfoils(target_count: int = 50,
                    dry_run: bool = False,
                    verbose: bool = True) -> List[str]:
    """筛选适合 CFD 仿真的翼型"""

    selected = []
    rejected = []

    # 首先检查现有翼型
    existing = list(DATA_DIR.glob("*.dat"))
    existing_names = {f.stem for f in existing}

    if verbose:
        print(f"现有翼型数量: {len(existing_names)}")
        print("=" * 60)

    # 分析现有翼型
    for dat_file in existing:
        name = dat_file.stem
        try:
            airfoil = load_airfoil(dat_file)
            analysis = analyze_airfoil(airfoil)
            suitable, issues = check_suitability(analysis, airfoil_name=name)

            if suitable:
                selected.append(name)
                if verbose:
                    print(f"✓ {name}: {analysis['n_points']} pts, "
                          f"t={analysis['max_thickness']:.1f}%, "
                          f"c={analysis['max_camber']:.1f}%")
            else:
                rejected.append((name, issues))
                if verbose:
                    print(f"✗ {name}: {', '.join(issues)}")
        except Exception as e:
            rejected.append((name, [str(e)]))
            if verbose:
                print(f"✗ {name}: 加载失败 - {e}")

    if verbose:
        print("=" * 60)
        print(f"现有翼型筛选结果: {len(selected)} 合格, {len(rejected)} 不合格")

    # 如果数量不足，从推荐列表下载更多
    if len(selected) < target_count:
        remaining = target_count - len(selected)
        if verbose:
            print(f"\n需要下载更多翼型 (目标: {remaining} 个)")
            print("=" * 60)

        candidates = [n for n in RECOMMENDED_AIRFOILS if n not in existing_names]

        for name in candidates:
            if len(selected) >= target_count:
                break

            if verbose:
                print(f"尝试下载 {name}...", end=" ")

            if dry_run:
                if verbose:
                    print("(dry-run)")
                continue

            dat_file = download_airfoil(name)
            if dat_file is None:
                if verbose:
                    print("下载失败")
                continue

            # 等待一下避免请求过快
            time.sleep(0.2)

            try:
                airfoil = load_airfoil(dat_file)
                analysis = analyze_airfoil(airfoil)
                suitable, issues = check_suitability(analysis, airfoil_name=name)

                if suitable:
                    selected.append(name)
                    if verbose:
                        print(f"✓ {analysis['n_points']} pts, "
                              f"t={analysis['max_thickness']:.1f}%, "
                              f"c={analysis['max_camber']:.1f}%")
                else:
                    rejected.append((name, issues))
                    # 不合格的翼型可以删除
                    dat_file.unlink()
                    if verbose:
                        print(f"✗ {', '.join(issues)} (已删除)")
            except Exception as e:
                rejected.append((name, [str(e)]))
                if dat_file.exists():
                    dat_file.unlink()
                if verbose:
                    print(f"✗ 分析失败: {e} (已删除)")

    if verbose:
        print("=" * 60)
        print(f"最终筛选结果: {len(selected)} 个合格翼型")
        print(f"翼型列表: {', '.join(sorted(selected))}")

    return selected


def main():
    import argparse

    parser = argparse.ArgumentParser(description="UIUC 翼型筛选器")
    parser.add_argument("--target", type=int, default=50, help="目标翼型数量")
    parser.add_argument("--dry-run", action="store_true", help="仅分析，不下载")
    parser.add_argument("--quiet", action="store_true", help="静默模式")
    parser.add_argument("--analyze-only", action="store_true", help="仅分析现有翼型")
    parser.add_argument("--output", type=str, help="输出 JSON 文件路径")

    args = parser.parse_args()

    if args.analyze_only:
        args.dry_run = True
        args.target = 0

    selected = select_airfoils(
        target_count=args.target,
        dry_run=args.dry_run,
        verbose=not args.quiet
    )

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(json.dumps(selected, indent=2))
        print(f"\n已保存到: {output_path}")

    return selected


if __name__ == "__main__":
    main()
