
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class Logger:
    def __init__(self,config):
        self.use_wandb = config.get('use_wandb', False) and WANDB_AVAILABLE

        if self.use_wandb:
            wandb.init(
                project = 'ConVneXt_study',
                name = config.get('wandb_run_name', f"stage{config['stage']}") ,
                config = config,
            )

    def log(self, metrics: dict):
        if self.use_wandb:
            wandb.log(metrics)
        else:
            pass

    def update_config(self, info:dict):
        if self.use_wandb:
            wandb.config.update(info)

    def finish(self):
        if self.use_wandb:
            wandb.finish()

