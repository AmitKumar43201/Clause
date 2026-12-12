from pathlib import Path
from tomllib import TOMLDecodeError
from config.config import Config
from utils.errors import ConfigError

from platformdirs import user_config_dir, user_data_dir

CONFIG_FILE_NAME = 'config.toml'

def get_config_dir() -> Path:
    return Path(user_config_dir('clause'))

def get_system_config_path() -> Path:
    return get_config_dir() / CONFIG_FILE_NAME

def _parse_toml(path: Path):
    try:
        pass
    except TOMLDecodeError:
        raise ConfigError()

def load_config(cwd:Path | None = None):
    cwd = cwd or Path.cwd()
    
    # system_path =  




if __name__ == '__main__':
    s = user_config_dir('fig')
    s1 = user_data_dir('us')
    print(s)
    print(s1)
    print(Path.cwd())