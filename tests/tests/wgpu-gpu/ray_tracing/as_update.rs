//! A BLAS created with `PreferUpdate` and `ALLOW_UPDATE` is updated in place
//! once built, and only from the geometry of its last submitted build.

use std::mem;

use crate::ray_tracing::acceleration_structure_limits;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;
use wgpu_test::{
    fail, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        BLAS_UPDATE_IN_PLACE,
        BLAS_UPDATE_CHANGED_GEOMETRY,
        BLAS_UPDATE_AFTER_FAILED_SUBMIT,
        BLAS_UPDATE_OUT_OF_ORDER,
        BLAS_UPDATE_SAME_ENCODER,
    ]);
}

fn parameters() -> TestParameters {
    TestParameters::default()
        .test_features_limits()
        .limits(acceleration_structure_limits())
        .features(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
}

/// Waits for the GPU: a fault of the last submission is the test's.
fn wait(ctx: &TestingContext) {
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
}

/// A BLAS made to be updated, with room for two triangles.
struct Updated {
    vertices: Buffer,
    two: BlasTriangleGeometrySizeDescriptor,
    one: BlasTriangleGeometrySizeDescriptor,
    blas: Blas,
}

impl Updated {
    fn new(ctx: &TestingContext) -> Self {
        Self::over(ctx, None)
    }

    /// Over the vertices of another one, or its own.
    fn over(ctx: &TestingContext, vertices: Option<&Buffer>) -> Self {
        let positions: [[f32; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let vertices = vertices.cloned().unwrap_or_else(|| {
            ctx.device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&positions),
                usage: BufferUsages::BLAS_INPUT,
            })
        });
        let size = |vertex_count| BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count,
            index_format: None,
            index_count: None,
            flags: AccelerationStructureGeometryFlags::empty(),
        };
        let blas = ctx.device.create_blas(
            &CreateBlasDescriptor {
                label: Some("updated BLAS"),
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE
                    | AccelerationStructureFlags::ALLOW_UPDATE,
                update_mode: AccelerationStructureUpdateMode::PreferUpdate,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size(6)],
            },
        );
        Self {
            vertices,
            two: size(6),
            one: size(3),
            blas,
        }
    }

    fn entry<'a>(&'a self, size: &'a BlasTriangleGeometrySizeDescriptor) -> BlasBuildEntry<'a> {
        BlasBuildEntry {
            blas: &self.blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size,
                vertex_buffer: &self.vertices,
                first_vertex: 0,
                vertex_stride: mem::size_of::<[f32; 3]>() as BufferAddress,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }
    }

    fn encode(
        &self,
        ctx: &TestingContext,
        size: &BlasTriangleGeometrySizeDescriptor,
    ) -> CommandBuffer {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.build_acceleration_structures([&self.entry(size)], []);
        encoder.finish()
    }
}

#[gpu_test]
static BLAS_UPDATE_IN_PLACE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_in_place);

fn blas_update_in_place(ctx: TestingContext) {
    let updated = Updated::new(&ctx);
    // a full build, then two updates of it
    for _ in 0..3 {
        ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    }
    wait(&ctx);
}

#[gpu_test]
static BLAS_UPDATE_CHANGED_GEOMETRY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_changed_geometry);

fn blas_update_changed_geometry(ctx: TestingContext) {
    let updated = Updated::new(&ctx);
    // Fewer triangles than the last build, then more again: within the sizes
    // of the creation, so allowed, and each one a full build. An update of
    // either would be refused by the backend.
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    ctx.queue.submit([updated.encode(&ctx, &updated.one)]);
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    // (and the last one is updated)
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    wait(&ctx);
}

#[gpu_test]
static BLAS_UPDATE_AFTER_FAILED_SUBMIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_after_failed_submit);

fn blas_update_after_failed_submit(ctx: TestingContext) {
    // (The vertices are those of a BLAS already built: a failed submission
    // leaves the buffers it was the first to use without their transition.)
    let built = Updated::new(&ctx);
    ctx.queue.submit([built.encode(&ctx, &built.two)]);
    let updated = Updated::over(&ctx, Some(&built.vertices));
    let never_built = Updated::over(&ctx, Some(&built.vertices));
    let mut tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
        label: Some("TLAS"),
        max_instances: 1,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: AccelerationStructureUpdateMode::Build,
    });
    tlas[0] = Some(TlasInstance::new(
        &never_built.blas,
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        0,
        0xFF,
    ));
    // The first build of the BLAS is in a submission that fails on its
    // second command buffer (a TLAS over a BLAS never built): nothing of it
    // reaches the queue.
    let build = updated.encode(&ctx, &updated.two);
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures([], [&tlas]);
    let failing = encoder.finish();
    fail(
        &ctx.device,
        || {
            ctx.queue.submit([build, failing]);
        },
        Some("is used before it is built"),
    );
    // So this one is its first build, not an update of a structure that was
    // never built.
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    wait(&ctx);
}

#[gpu_test]
static BLAS_UPDATE_OUT_OF_ORDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_out_of_order);

fn blas_update_out_of_order(ctx: TestingContext) {
    let updated = Updated::new(&ctx);
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    // Encoded as an update of the two triangles, but submitted after a build
    // of one: there is nothing left for it to update.
    let update = updated.encode(&ctx, &updated.two);
    let rebuild = updated.encode(&ctx, &updated.one);
    ctx.queue.submit([rebuild]);
    fail(
        &ctx.device,
        || {
            ctx.queue.submit([update]);
        },
        Some("was encoded as an update in place"),
    );
    wait(&ctx);
}

#[gpu_test]
static BLAS_UPDATE_SAME_ENCODER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_same_encoder);

fn blas_update_same_encoder(ctx: TestingContext) {
    let updated = Updated::new(&ctx);
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    // Two builds of the BLAS in one encoder: the second follows the first,
    // not the build submitted last, so it is a full build of two triangles
    // over one, and the third an update of the second.
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures([&updated.entry(&updated.one)], []);
    encoder.build_acceleration_structures([&updated.entry(&updated.two)], []);
    encoder.build_acceleration_structures([&updated.entry(&updated.two)], []);
    ctx.queue.submit([encoder.finish()]);
    // (and the next one updates what that encoder left)
    ctx.queue.submit([updated.encode(&ctx, &updated.two)]);
    wait(&ctx);
}
