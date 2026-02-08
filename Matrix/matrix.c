#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Function to print a matrix to a file */
void write_matrix(FILE *fp, int rows, int cols, int matrix[rows][cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            fprintf(fp, "%4d ", matrix[i][j]);
        }
        fprintf(fp, "\n");
    }
}

/* Main program */
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int K = 120, M = 50, N = 50, P = 50;

    MPI_Bcast(&K, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&P, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (K % size != 0)
    {
        if (rank == 0)
            printf("K must be divisible by number of processes\n");
        MPI_Finalize();
        return 1;
    }

    int (*A)[M][N] = NULL;
    int (*B)[N][P] = NULL;
    int (*R)[M][P] = NULL;

    if (rank == 0)
    {
        A = malloc(K * sizeof(*A));
        B = malloc(K * sizeof(*B));
        R = malloc(K * sizeof(*R));

        for (int k = 0; k < K; k++)
        {
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++)
                    A[k][i][j] = rand() % 10;

            for (int i = 0; i < N; i++)
                for (int j = 0; j < P; j++)
                    B[k][i][j] = rand() % 10;
        }
    }

    int localK = K / size;
    int localA[localK][M][N];
    int localB[localK][N][P];
    int localR[localK][M][P];

    MPI_Scatter(A, localK * M * N, MPI_INT,
                localA, localK * M * N, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(B, localK * N * P, MPI_INT,
                localB, localK * N * P, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* Matrix multiplication */
    for (int k = 0; k < localK; k++)
    {
        for (int i = 0; i < M; i++)
        {
            for (int j = 0; j < P; j++)
            {
                localR[k][i][j] = 0;
                for (int l = 0; l < N; l++)
                    localR[k][i][j] += localA[k][i][l] * localB[k][l][j];
            }
        }
    }

    double end = MPI_Wtime();
    double localTime = end - start;

    MPI_Gather(localR, localK * M * P, MPI_INT,
               R, localK * M * P, MPI_INT, 0, MPI_COMM_WORLD);

    double maxTime;
    MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    /* Ordered printing of process times */
    for (int i = 0; i < size; i++)
    {
        if (rank == i)
        {
            printf("Process %d: Time taken = %f seconds\n", rank, localTime);
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* Write output file with Matrix 1:, Matrix 2: ... */
    if (rank == 0)
    {
        FILE *fp = fopen("output.txt", "w");
        if (!fp)
            perror("output.txt");
        else
        {
            for (int k = 0; k < K; k++)
            {
                fprintf(fp, "Matrix %d:\n", k + 1); // <-- NEW FORMAT
                write_matrix(fp, M, P, R[k]);
                fprintf(fp, "\n"); // blank line between matrices
            }
            fclose(fp);
        }

        printf("\nTotal execution time (MAX across processes) = %f seconds\n", maxTime);
    }

    if (rank == 0)
    {
        free(A);
        free(B);
        free(R);
    }

    MPI_Finalize();
    return 0;
}
// mpicc -o matrix matrix.c
// mpirun -np 4 ./matrix
