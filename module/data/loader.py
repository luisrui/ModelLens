from typing import Any
from torch.utils.data.distributed import DistributedSampler
from module.data.dataset import *

def get_dataset_and_dataloader(args: Any):
    use_distributed = bool(getattr(args, "use_ddp", False)) and bool(getattr(args, "is_distributed", False))
    ood_mode = str(getattr(args, "ood_split_mode", "test"))
    val_mode = str(getattr(args, "val_split_mode", "val"))
    test_mode = str(getattr(args, "test_split_mode", "test"))
    if test_mode == val_mode and bool(getattr(args, "is_train", True)):
        raise ValueError(
            f"val_split_mode and test_split_mode are both {val_mode!r}: the checkpoint would be "
            "selected and evaluated on the same data. Set test_split_mode to a held-out split."
        )
    num_workers = int(getattr(args, "num_workers", 8))
    pin_memory = bool(getattr(args, "pin_memory", True))
    persistent_workers = getattr(args, "persistent_workers", None)
    if args.loss_type == "ensemble" or args.loss_type == "listwise_pairwise":
        list_train_dataset = ListwiseDataset(args, mode="train")
        pair_train_dataset = PairwiseDataset(args, mode="train")

        list_drop_last = len(list_train_dataset) >= args.batch_size
        pair_drop_last = len(pair_train_dataset) >= args.pair_batch_size

        if not list_drop_last:
            print(
                f"[loader] list_train_dataset is small (n={len(list_train_dataset)} < batch_size={args.batch_size}); "
                "set drop_last=False to avoid empty loader."
            )
        if not pair_drop_last:
            print(
                f"[loader] pair_train_dataset is small (n={len(pair_train_dataset)} < pair_batch_size={args.pair_batch_size}); "
                "set drop_last=False to avoid empty loader."
            )

        list_sampler = (
            DistributedSampler(list_train_dataset, shuffle=True, drop_last=list_drop_last)
            if use_distributed
            else None
        )
        pair_sampler = (
            DistributedSampler(pair_train_dataset, shuffle=True, drop_last=pair_drop_last)
            if use_distributed
            else None
        )

        list_train_loader = make_listwise_dataloader(
            list_train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            sampler=list_sampler,
            drop_last=list_drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        pair_train_loader = make_pairwise_dataloader(
            pair_train_dataset,
            batch_size=args.pair_batch_size,
            shuffle=True,
            sampler=pair_sampler,
            drop_last=pair_drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

        if len(list_train_loader) == 0 or len(pair_train_loader) == 0:
            raise ValueError(
                "[loader] Empty train loader under loss_type=ensemble. "
                "Please reduce batch_size/pair_batch_size or disable ms_repr_only, "
                "or switch to loss_type=listwise_pointwise."
            )
        train_loader = EnsembleLoader(list_train_loader, pair_train_loader)

        val_dataset = ListwiseDataset(args, mode=val_mode)
        val_loader = make_listwise_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_dataset = ListwiseDataset(args, mode=test_mode)
        test_loader = make_listwise_dataloader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_ood_dataset = ListwiseDataset(args, mode=ood_mode)
        test_ood_loader = make_listwise_dataloader(
            test_ood_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        return (
            list_train_dataset, train_loader, val_dataset, val_loader, test_dataset, test_loader, test_ood_dataset, test_ood_loader
        )
    elif args.loss_type == "pairwise" or args.loss_type == "pairwise_pointwise":
        train_dataset = PairwiseDataset(args, mode="train")
        val_dataset = PairwiseDataset(args, mode=val_mode)
        test_dataset = PairwiseDataset(args, mode=test_mode)
        test_ood_dataset = PairwiseDataset(args, mode=ood_mode)
        train_sampler = (
            DistributedSampler(train_dataset, shuffle=True, drop_last=True)
            if use_distributed
            else None
        )
        train_loader = make_pairwise_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            sampler=train_sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        val_loader = make_pairwise_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_loader = make_pairwise_dataloader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_ood_loader = make_pairwise_dataloader(
            test_ood_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        return (
            train_dataset, train_loader, val_dataset, val_loader, test_dataset, test_loader, test_ood_dataset, test_ood_loader
        )
    elif args.loss_type == "listwise_pointwise" or args.loss_type == "listwise":
        train_dataset = ListwiseDataset(args, mode="train")
        val_dataset = ListwiseDataset(args, mode=val_mode)
        test_dataset = ListwiseDataset(args, mode=test_mode)
        test_ood_dataset = ListwiseDataset(args, mode=ood_mode)
        train_sampler = (
            DistributedSampler(train_dataset, shuffle=True, drop_last=True)
            if use_distributed
            else None
        )
        train_loader = make_listwise_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            sampler=train_sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        val_loader = make_listwise_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_loader = make_listwise_dataloader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        test_ood_loader = make_listwise_dataloader(
            test_ood_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        return (
            train_dataset, train_loader, val_dataset, val_loader, test_dataset, test_loader, test_ood_dataset, test_ood_loader
        )
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
