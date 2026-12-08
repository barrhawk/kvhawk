## Summary
<!-- What and why, in 1-3 lines. -->

## Track
- [ ] CPU
- [ ] Docs
- [ ] GPU Research

## Verification
Command:
```
```
Output:
```
```

## Checklist
- [ ] Zero-PyTorch purity checked: `python3 -c "import sys, kvhawk; assert 'torch' not in sys.modules"`
- [ ] Pure-CPU pytest passes
- [ ] No hardcoded local paths or secrets
- [ ] Receipts included (`scripts/audit_platos_light_receipts.py`) and negative results reported, if benchmark/research
