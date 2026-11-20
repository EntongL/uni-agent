# Supply the SAME base image as the validated training node. The snapshot
# supplies Python/CANN/source trees; OS libraries must match the source host.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
ADD environment.tar /
ENV PATH=/home/work/user-job-dir/app/lib/py/venv/bin:/usr/local/python3.12.13/bin:${PATH} \
    PYTHONPATH=/home/work/user-job-dir/app/lib/py/uni-agent:/home/work/user-job-dir/app/lib/py/uni-agent/verl \
    DEVICE=npu VERL_PLATFORM=huawei RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 \
    RAY_DATA_HOME=/home/work/user-job-dir/app
WORKDIR /home/work/user-job-dir/app/lib/py/uni-agent
ENTRYPOINT ["bash", "examples/ascend_triton/docker/entrypoint.sh"]
CMD ["check"]
